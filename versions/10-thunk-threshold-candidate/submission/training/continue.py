"""Fine-tune our two 300-epoch models at a fixed threshold of 0.50."""
import argparse
import os
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def block(a,b,bn=False,dilation=1):
    layers=[]
    for i in range(2):
        layers.append(nn.Conv2d(a if i==0 else b,b,3,padding=dilation,dilation=dilation))
        if bn: layers.append(nn.BatchNorm2d(b))
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self,bn=False,dilation=1,aux=False):
        super().__init__();self.aux=aux
        self.enc1=block(1,16,bn);self.enc2=block(16,32,bn);self.enc3=block(32,64,bn)
        self.bridge=block(64,128,bn,dilation)
        self.dec3=block(192,64,bn);self.dec2=block(96,32,bn);self.dec1=block(48,16,bn)
        self.head=nn.Conv2d(16,1,1)
        if aux:self.aux3=nn.Conv2d(64,1,1);self.aux2=nn.Conv2d(32,1,1)
    def forward(self,x,aux=False):
        a=self.enc1(x);b=self.enc2(F.max_pool2d(a,2));c=self.enc3(F.max_pool2d(b,2))
        d=self.bridge(F.max_pool2d(c,2))
        e=self.dec3(torch.cat((F.interpolate(d,scale_factor=2.),c),1))
        f=self.dec2(torch.cat((F.interpolate(e,scale_factor=2.),b),1))
        out=self.head(self.dec1(torch.cat((F.interpolate(f,scale_factor=2.),a),1)))
        return (out,[self.aux3(e),self.aux2(f)]) if aux and self.aux else out


@torch.no_grad()
def fold(model):
    state={}
    for name in ('enc1','enc2','enc3','bridge','dec3','dec2','dec1'):
        module=getattr(model,name)
        for ci,bi,ti in ((0,1,0),(3,4,2)):
            conv,bn=module[ci],module[bi];scale=bn.weight/torch.sqrt(bn.running_var+bn.eps)
            state[f'{name}.{ti}.weight']=(conv.weight*scale[:,None,None,None]).detach().clone()
            state[f'{name}.{ti}.bias']=((conv.bias-bn.running_mean)*scale+bn.bias).detach().clone()
    for key in ('weight','bias'):state['head.'+key]=getattr(model.head,key).detach().clone()
    return state


def loss(logits,y,focal=False):
    logits=logits.float();p=logits.sigmoid()
    b=F.binary_cross_entropy_with_logits(logits,y,reduction='none')
    data=b.mean()
    if focal:
        pt=torch.where(y>.5,p,1-p);data=.5*data+.5*(b*(1-pt).square()).mean()
    return data+1.5*(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))


@torch.inference_mode()
def evaluate(model,x,y):
    model.eval();counts=torch.zeros(3,device='cuda',dtype=torch.int64)
    for i in range(0,len(x),32):
        pred=model(x[i:i+32]).float()>0;truth=y[i:i+32].bool()
        counts+=torch.stack(((pred&truth).sum(),(pred&~truth).sum(),(~pred&truth).sum()))
    tp,fp,fn=counts.cpu().tolist()
    return dict(dice=2*tp/max(2*tp+fp+fn,1),tp=tp,fp=fp,fn=fn,
                precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),threshold=.5)


@torch.no_grad()
def refresh(model,x):
    saved=[]
    for m in model.modules():
        if isinstance(m,nn.BatchNorm2d):
            saved.append((m,m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone(),m.momentum))
            m.reset_running_stats();m.momentum=None
    model.train()
    for i in range(0,1280,32):model(x[i:i+32])
    model.eval()
    return saved


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    assert Path.cwd().resolve()==Path('[REMOTE_WORK_ROOT]')
    assert os.environ.get('SLURM_JOB_ID') and torch.cuda.is_available()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    raw=np.array(np.load('data/data.npy',mmap_mode='r')[:1600],dtype=np.float64)
    mean=raw.mean((1,2),keepdims=True);std=raw.std((1,2),keepdims=True)
    raw-=mean;np.divide(raw,std,out=raw,where=std!=0)
    x=torch.from_numpy(raw.astype(np.float32)[:,None]).cuda();del raw
    y=torch.from_numpy(np.array(np.load('data/label.npy',mmap_mode='r')[:1600],dtype=np.float32)[:,None]).cuda()
    source_dir=Path('outputs/slurm-1171593/learn570-training')
    specs=[dict(name=name,epochs=100,augment=True,focal=True,aux=True,dilation=d,refresh=True)
           for name,d in [('bn_full300',1),('bn_dilate300',2)]]
    write(args.output/'protocol.json',dict(initial=str(source_dir),epochs=100,optimizer='fresh AdamW',
          initial_lr=.00015,minimum_lr=.00001,seed=20261120,threshold=.5,batch=32,
          selection='maximum calibration Dice including epoch 0',train=[0,1280],
          calibration=[1280,1440],audit=[1440,1600],specs=specs))
    summaries=[]
    for spec in specs:
        folder=args.output/spec['name'];folder.mkdir();seed=20261120
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=Net(True,spec['dilation'],spec['aux']).cuda();folded=Net(False,spec['dilation']).cuda()
        initial_path=source_dir/spec['name']/'best.pt'
        initial=torch.load(initial_path,map_location='cpu',weights_only=True)
        model.load_state_dict(initial['unfolded'])
        folded.load_state_dict(initial['model'])
        baseline=evaluate(folded,x[1280:1440],y[1280:1440])
        assert abs(baseline['dice']-initial['training']['calibration']['dice'])<.0001
        record=dict(spec=spec,epoch=0,statistics='initial',calibration=baseline,
                    initial_checkpoint=str(initial_path),initial_calibration=baseline)
        torch.save(dict(model=initial['model'],unfolded=initial['unfolded'],training=record),folder/'best.pt')
        write(folder/'best.json',record)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.00015,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,spec['epochs'],eta_min=.00001)
        scaler=torch.amp.GradScaler('cuda');best=baseline['dice'];history=[];started=time.perf_counter()
        for epoch in range(1,spec['epochs']+1):
            model.train();order=torch.randperm(1280,device='cuda');epoch_start=time.perf_counter()
            total_loss=0.
            for i in range(0,1280,32):
                idx=order[i:i+32];bx,by=x[idx],y[idx]
                if random.random()<.5:bx,by=bx.flip(-1),by.flip(-1)
                if random.random()<.5:bx,by=bx.flip(-2),by.flip(-2)
                if spec['augment']:
                    angle=(torch.rand(len(bx),device='cuda')*2-1)*.2;scale=.85+.3*torch.rand(len(bx),device='cuda')
                    theta=torch.zeros(len(bx),2,3,device='cuda');theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
                    theta[:,0,1]=-angle.sin()*scale;theta[:,1,0]=angle.sin()*scale
                    theta[:,:,2]=(torch.rand(len(bx),2,device='cuda')*2-1)*.1
                    grid=F.affine_grid(theta,bx.shape,align_corners=False)
                    bx=F.grid_sample(bx,grid,align_corners=False);by=F.grid_sample(by,grid,mode='nearest',align_corners=False)
                    bx=bx+torch.randn_like(bx)*(.02*random.random())
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):result=model(bx,aux=spec['aux'])
                logits,aux=result if spec['aux'] else (result,[])
                objective=loss(logits,by,spec['focal'])
                for a in aux:
                    target=F.adaptive_max_pool2d(by,a.shape[-2:]);a=a.float();ap=a.sigmoid()
                    objective=objective+.25*(F.binary_cross_entropy_with_logits(a,target)+1-(2*(ap*target).sum()+1)/(ap.sum()+target.sum()+1))
                if not torch.isfinite(objective):raise RuntimeError('nonfinite loss')
                scaler.scale(objective).backward();scaler.step(optimizer);scaler.update();total_loss+=float(objective.detach())
            scheduler.step()
            if epoch==1 or epoch%5==0:
                for statistics in (['augmented','train_refresh'] if spec['refresh'] and epoch%20==0 else ['augmented']):
                    saved=refresh(model,x) if statistics=='train_refresh' else []
                    model.eval();folded.load_state_dict(fold(model));folded.eval()
                    with torch.inference_mode():
                        a,b=model(x[1280:1282]),folded(x[1280:1282])
                        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-3);error=float((a-b).abs().max())
                    metrics=evaluate(folded,x[1280:1440],y[1280:1440])
                    row=dict(epoch=epoch,calibration=metrics,statistics=statistics,fold_max_abs=error,loss=total_loss/40,
                             seconds=time.perf_counter()-epoch_start)
                    if metrics['dice']>best:
                        best=metrics['dice'];record=dict(spec=spec,epoch=epoch,statistics=statistics,calibration=metrics,fold_max_abs=error,initial_checkpoint=str(initial_path),initial_calibration=baseline)
                        torch.save(dict(model={k:v.detach().cpu() for k,v in folded.state_dict().items()},
                                        unfolded={k:v.detach().cpu() for k,v in model.state_dict().items()},training=record),folder/'best.pt')
                        write(folder/'best.json',record)
                    history.append(row);write(folder/'history.json',history)
                    print(f"ARM={spec['name']} EPOCH={epoch} DICE={metrics['dice']:.6f} BEST={best:.6f} STATS={statistics} SECONDS={row['seconds']:.2f}",flush=True)
                    for m,mean,var,n,momentum in saved:
                        m.running_mean.copy_(mean);m.running_var.copy_(var);m.num_batches_tracked.copy_(n);m.momentum=momentum
        state=torch.load(folder/'best.pt',map_location='cpu',weights_only=False);folded.load_state_dict(state['model'])
        record=state['training'];record['audit']=evaluate(folded,x[1440:],y[1440:]);record['all320']=evaluate(folded,x[1280:],y[1280:])
        record['seconds']=time.perf_counter()-started;record['checkpoint']=str(folder/'best.pt')
        record['sha256']=hashlib.sha256((folder/'best.pt').read_bytes()).hexdigest()
        record['parameters']=sum(t.numel() for t in state['model'].values())
        write(folder/'results.json',record);summaries.append(record);write(args.output/'summary.json',summaries)
        print('ARM_COMPLETED',json.dumps(record),flush=True)
        del model,folded,optimizer,scheduler;torch.cuda.empty_cache()
    winner=max(summaries,key=lambda row:row['calibration']['dice'])
    write(args.output/'selection.json',winner)
    print('FINETUNE_COMPLETED',winner['checkpoint'],flush=True)


if __name__=='__main__':main()
