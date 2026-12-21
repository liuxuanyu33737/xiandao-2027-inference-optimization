"""Train a same-size attention/spatial student from scratch, with and without the improved teacher."""
import os,sys,json,math,importlib.util
from pathlib import Path
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
spec=importlib.util.spec_from_file_location("student_helpers",Path("experiments/teacher_upgrade_20261123/student.py").resolve())
helpers=importlib.util.module_from_spec(spec);spec.loader.exec_module(helpers)
from prune_fit import base
from exit_fit import Attention,attach
TEACHER=Path("outputs/slurm-1194684/teacher/results.json")
EPOCHS=180
class Head(nn.Module):
    def __init__(self,point):
        super().__init__();self.point=point;self.spatial=nn.Conv2d(16,1,3,padding=1)
        nn.init.zeros_(self.spatial.weight);nn.init.zeros_(self.spatial.bias)
    def forward(self,x):return self.point(x)+self.spatial(x)
def network():
    net=base.recipe.Net(True,2,True,16).cuda()
    net.bridge[0]=nn.Conv2d(64,112,3,padding=2,dilation=2).cuda()
    net.bridge[1]=nn.BatchNorm2d(112).cuda()
    net.bridge[3]=nn.Conv2d(112,128,3,padding=2,dilation=2).cuda()
    for m in net.modules():
        if isinstance(m,nn.Conv2d):nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
    net.head=Head(net.head).cuda()
    net.attention_adapter=Attention(1.).cuda()
    attach(net,net.attention_adapter)
    return net
def main():
    out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"fresh";out.mkdir(parents=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    x,y=base.data();teacher=json.loads(TEACHER.read_text())
    soft=torch.zeros_like(y[:1280])
    with torch.no_grad():
        for name,weight in teacher["ensemble"].items():
            ck=torch.load(teacher["checkpoints"][name],map_location="cpu",weights_only=False)
            width=ck.get("width",24 if name=="old24" else 32)
            model=base.recipe.Net(False,2,False,width).cuda().eval();model.load_state_dict(ck["model"])
            for i in range(0,1280,16):
                b=x[i:i+16];soft[i:i+16]+=.5*weight*(model(b)+model(b.flip(-1)).flip(-1))
            del model
    soft=soft.half();rows=[]
    for name,kd_weight in (("scratch_control",0.),("scratch_kd",.7)):
        seed=233137;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        rng=torch.Generator(device="cuda").manual_seed(seed+19)
        net=network()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        scaler=torch.amp.GradScaler("cuda")
        ema={k:v.detach().clone() for k,v in net.state_dict().items()}
        history=[];best=-1.
        for ep in range(1,EPOCHS+1):
            rate=.00003+.5*(.001-.00003)*(1+math.cos(math.pi*ep/EPOCHS))
            if ep<=5:rate*=ep/5
            for g in opt.param_groups:g["lr"]=rate
            net.train();total=0.
            for ids in torch.randperm(1280,device="cuda",generator=rng).split(32):
                bx,by,bt=x[ids],y[ids],soft[ids].float()
                if torch.rand((),device="cuda",generator=rng).item()<.5:bx,by,bt=bx.flip(-1),by.flip(-1),bt.flip(-1)
                affine=torch.rand((),device="cuda",generator=rng).item()<.2
                if affine:
                    angle=(torch.rand(len(bx),device="cuda",generator=rng)*2-1)*.15
                    scale=.9+.2*torch.rand(len(bx),device="cuda",generator=rng)
                    theta=torch.zeros(len(bx),2,3,device="cuda")
                    theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
                    theta[:,0,1]=-angle.sin()*scale;theta[:,1,0]=angle.sin()*scale
                    theta[:,:,2]=(torch.rand(len(bx),2,device="cuda",generator=rng)*2-1)*.08
                    grid=F.affine_grid(theta,bx.shape,align_corners=False)
                    bx=F.grid_sample(bx,grid,align_corners=False,padding_mode="reflection")
                    by=F.grid_sample(by,grid,mode="nearest",align_corners=False,padding_mode="reflection")
                    bt=F.grid_sample(bt,grid,align_corners=False,padding_mode="reflection")
                else:
                    dx,dy=torch.randint(-5,6,(2,),device="cuda",generator=rng).tolist()
                    pair=F.pad(torch.cat((bx,by,bt),1),(5,5,5,5),mode="reflect")
                    bx,by,bt=pair[:,:,5+dy:133+dy,5+dx:133+dx].chunk(3,1)
                bx=bx+torch.randn(bx.shape,device="cuda",generator=rng)*(.01*torch.rand((),device="cuda",generator=rng))
                with torch.autocast("cuda",dtype=torch.float16):z,aux=net(bx,aux=True)
                z=z.float();loss=base.recipe.loss(z,by)
                for a in aux:
                    target=F.adaptive_max_pool2d(by,a.shape[-2:]);p=a.float().sigmoid()
                    loss=loss+.2*(F.binary_cross_entropy_with_logits(a.float(),target)+1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1))
                near=1+4*F.max_pool2d(by,5,1,2)
                kd=F.binary_cross_entropy_with_logits(z/2,(bt/2).sigmoid(),reduction="none")
                loss=loss+kd_weight*min(1.,ep/10)*4*(near*kd).sum()/near.sum()
                assert torch.isfinite(loss).item(),(name,ep)
                opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.step(opt);scaler.update()
                with torch.no_grad():
                    current=net.state_dict()
                    for key,value in current.items():
                        if value.dtype.is_floating_point:ema[key].mul_(.995).add_(value,alpha=.005)
                        else:ema[key].copy_(value)
                total+=float(loss.detach())
            if ep not in (1,5,10,20,40,60,90,120,150,180):continue
            current={k:v.detach().clone() for k,v in net.state_dict().items()}
            for kind in ("raw","ema"):
                net.load_state_dict(current if kind=="raw" else ema)
                saved=helpers.refresh(net,x);q=helpers.assess(net,x,y)
                history.append(dict(epoch=ep,kind=kind,cal=q,loss=total/40))
                if q>best:
                    best=q
                    torch.save(dict(model=helpers.fold(net),spatial={k:v.detach().cpu().clone() for k,v in net.head.spatial.state_dict().items()},attention={k:v.detach().cpu().clone() for k,v in net.attention_adapter.state_dict().items()},attention_scale=1.,epoch=ep,kind=kind,cal=q,kd=kd_weight,seed=seed,plan={"bridge":112},teacher=teacher["chosen"]),out/(name+".pt"))
                for m,mean,var,n,momentum in saved:
                    m.running_mean.copy_(mean);m.running_var.copy_(var);m.num_batches_tracked.copy_(n);m.momentum=momentum
            net.load_state_dict(current)
            print("FRESH",name,ep,best,q,flush=True)
            (out/"progress.json").write_text(json.dumps(dict(completed=rows,current=name,curve=history),indent=2))
        rows.append(dict(name=name,kd=kd_weight,seed=seed,best_cal=best,curve=history,checkpoint=str(out/(name+".pt"))))
    report=dict(teacher=teacher,rows=rows,chosen=max(rows,key=lambda r:r["best_cal"])["name"],epochs=EPOCHS,train=[0,1280],cal=[1280,1440],audit=[1440,1600],note="Fresh 112-channel student. All convolutions, attention and spatial readout trained. BN and auxiliary heads training-only. Full forward deployment, old Early Exit head not reused. One matched seed for this fresh-training comparison.")
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",{r["name"]:r["best_cal"] for r in rows},flush=True)
if __name__=="__main__":main()
