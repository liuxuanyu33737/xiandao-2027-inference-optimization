"""Remove complete internal conv channels after estimating redundancy on training data."""
import json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
SUB=Path("outputs/slurm-1188178/confirm/verified/submission").resolve()
if (HERE.parent/"early_exit/exit.pt").is_file():SUB=HERE.parent.parent
sys.path.insert(0,str(SUB/"training/early_exit"))
from exit_fit import network,Branch,base
PLANS={"light":{"bridge":112},"medium":{"enc3":48,"bridge":96,"dec3":48},"strong":{"enc2":16,"enc3":32,"bridge":64,"dec3":32,"dec2":16}}
def extract_gram(net,x):
    names=sorted({name for plan in PLANS.values() for name in plan})
    sums={};hooks=[]
    def collect(name,activation):
        width=activation.shape[1]
        rows=activation.detach().permute(0,2,3,1).reshape(-1,width)
        stride=max(1,len(rows)//4096)
        a=rows[::stride].float()
        sums[name]=sums.get(name,0)+(a.T@a).double()
    for name in names:hooks.append(getattr(net,name)[1].register_forward_hook(lambda m,i,o,n=name:collect(n,o)))
    with torch.no_grad():
        for ids in torch.randperm(1280,generator=torch.Generator().manual_seed(9231))[:320].split(16):net(x[ids])
    for h in hooks:h.remove()
    return {k:v.cpu().numpy() for k,v in sums.items()}
def prune_block(seq,gram,target):
    a,b=seq[0],seq[2]
    width=a.out_channels
    gram=gram/max(1.,np.max(np.diag(gram)))
    inv=np.linalg.inv(gram+1.e-5*np.eye(width))
    coeff=b.weight.detach().cpu().numpy().transpose(1,0,2,3).reshape(width,-1).astype("f8")
    remaining=np.arange(width)
    while len(remaining)>target:
        pos=int(np.argmin(np.sum(coeff**2,axis=1)/np.diag(inv)))
        keep=np.arange(len(remaining))!=pos
        col=inv[keep,pos];diag=inv[pos,pos]
        coeff=coeff[keep]-(col/diag)[:,None]*coeff[pos]
        inv=inv[keep][:,keep]-np.outer(col,col)/diag
        remaining=remaining[keep]
    def conv_like(c,ci,co):
        return nn.Conv2d(ci,co,c.kernel_size,padding=c.padding,dilation=c.dilation,bias=True).cuda()
    aa,bb=conv_like(a,a.in_channels,target),conv_like(b,target,b.out_channels)
    with torch.no_grad():
        ix=torch.as_tensor(remaining,device="cuda")
        aa.weight.copy_(a.weight[ix]);aa.bias.copy_(a.bias[ix])
        bb.weight.copy_(torch.from_numpy(coeff.reshape(target,b.out_channels,3,3).transpose(1,0,2,3).copy()).float())
        bb.bias.copy_(b.bias)
    seq[0]=aa;seq[2]=bb
    return remaining.tolist()
class Pipeline:
    def __init__(self,net):
        self.net=net
        self.exit=Branch().cuda().eval().requires_grad_(False)
        s=torch.load(SUB/"training/early_exit/exit.pt",map_location="cpu",weights_only=True)
        self.exit.load_state_dict(s["head"])
        self.w=s["w"].cuda();self.bias=s["b"];self.cut=s["cuts"]["10"]
        self.values={}
        def capture(key):
            def hook(m,i,o):self.values[key]=o
            return hook
        self.hooks=[net.enc1.register_forward_hook(capture("hi")),net.dec2.register_forward_hook(capture("lo"))]
    def __call__(self,x):
        full=self.net(x)
        hi=self.values.pop("hi");lo=self.values.pop("lo")
        early=self.exit(hi,lo)
        desc=torch.cat((lo.mean((2,3)),lo.square().mean((2,3))),1)
        gate=(desc@self.w+self.bias>=self.cut).view(-1,1,1,1)
        return full,early,gate
    def close(self):
        for h in self.hooks:h.remove()
@torch.no_grad()
def assess(pipe,x,y):
    outs=[]
    for batch in x[1280:1440].split(32):
        full,early,gate=pipe(batch)
        outs.append(torch.where(gate,early,full)>0)
    mask=torch.cat(outs);truth=y[1280:1440].bool()
    return 2*int((mask&truth).sum())/(int(mask.sum())+int(truth.sum()))
def main():
    root=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"fit"
    root.mkdir(parents=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    x,y=base.data()
    teacher=network()
    gram=extract_gram(teacher,x)
    teacherpipe=Pipeline(teacher)
    reference=assess(teacherpipe,x,y)
    with torch.no_grad():
        tf=[];te=[]
        for flip in (False,True):
            full_list=[];early_list=[]
            for xx in x[:1280].split(32):
                f,e,_=teacherpipe(xx.flip(-1) if flip else xx)
                full_list.append(f.half());early_list.append(e.half())
            tf.append(torch.cat(full_list));te.append(torch.cat(early_list))
    teacherpipe.close()
    rows={}
    for name,plan in PLANS.items():
        torch.manual_seed(9631);torch.cuda.manual_seed_all(9631)
        rng=torch.Generator(device="cuda").manual_seed(7771)
        net=network()
        indices={key:prune_block(getattr(net,key),gram[key],v) for key,v in plan.items()}
        pipe=Pipeline(net)
        opt=torch.optim.AdamW([p for key in plan for p in getattr(net,key).parameters()],lr=.00018,weight_decay=.00005)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.000012)
        curve=[];best=-1.
        for ep in range(25):
            if ep:
                for ix in torch.randperm(1280,device="cuda",generator=rng).split(32):
                    flip=int(torch.rand((),device="cuda",generator=rng).item()<.5)
                    bx=x[ix].flip(-1) if flip else x[ix];target=y[ix].flip(-1) if flip else y[ix]
                    f,e,_=pipe(bx)
                    weight=1+4*F.max_pool2d(target,5,1,2)
                    def distill(z,t):
                        soft=(t.float()/2).sigmoid()
                        return (F.binary_cross_entropy_with_logits(z/2,soft,reduction="none")*weight).sum()/weight.sum()
                    loss=.4*base.recipe.loss(f,target)+2*distill(f,tf[flip][ix])+.45*distill(e,te[flip][ix])
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                sched.step()
            if ep not in (0,2,6,12,18,24):continue
            q=assess(pipe,x,y);curve.append(dict(epoch=ep,cal=q))
            if q>best:
                best=q
                torch.save(dict(model=base.export(net),plan=plan,indices=indices,epoch=ep,cal=q),root/(name+".pt"))
            print(name,ep,q,best,flush=True)
        rows[name]=curve;pipe.close()
    (root/"fit.json").write_text(json.dumps(dict(reference=reference,plans=PLANS,curves=rows,train=[0,1280],calibration=[1280,1440],importance_images=320),indent=2))
    print("DONE",flush=True)
if __name__=="__main__":main()
