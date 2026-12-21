"""Fit a cheap exit on frozen features, then fit its gate on separate training images."""
import json,os,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
SUB=Path("outputs/slurm-1187825/attention/checked/submission").resolve()
if (HERE.parent/"attention/attention.pt").is_file():SUB=HERE.parent.parent
sys.path.insert(0,str(SUB/"training/attention"))
from fit import Attention,attach,base

def network():
    net=base.model().eval().requires_grad_(False)
    state=torch.load(SUB/"training/attention/attention.pt",map_location="cpu",weights_only=True)
    attention=Attention(state["scale"]).cuda().eval()
    attention.load_state_dict(state["weights"])
    attach(net,attention)
    return net
@torch.no_grad()
def extract(net,x):
    hi=[];lo=[];full=[]
    a=net.enc1.register_forward_hook(lambda m,i,o:hi.append(o.half()))
    b=net.dec2.register_forward_hook(lambda m,i,o:lo.append(o.half()))
    for v in x.split(32):full.append(net(v))
    a.remove();b.remove()
    return torch.cat(hi),torch.cat(lo),torch.cat(full)
class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.low=nn.Conv2d(32,4,3,padding=1)
        self.high=nn.Parameter(torch.zeros(4,16))
    def forward(self,h,l):
        p=F.pixel_unshuffle(h,2).reshape(len(h),16,4,64,64)
        z=self.low(l)+(p*self.high.T.reshape(1,16,4,1,1)).sum(1)
        return F.pixel_shuffle(z,2)
def counts(a,y):
    p=a>0
    return torch.stack((2*(p & y.bool()).flatten(1).sum(1),p.flatten(1).sum(1)+y.flatten(1).sum(1)),1).cpu().numpy()
def dice(c):
    num,den=c.sum(0)
    return float(num/den)
def main():
    out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"fit"
    out.mkdir(parents=True)
    torch.set_num_threads(4);torch.manual_seed(47219);torch.cuda.manual_seed_all(47219)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    x,y=base.data()
    net=network()
    h,l,t=extract(net,x)
    hf,lf,tf=extract(net,x[:1024].flip(-1))
    model=Branch().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,70,eta_min=.0001)
    for ep in range(1,71):
        for ids in torch.randperm(1024,device="cuda").split(32):
            flip=torch.rand(()).item()<.5
            hi,lo,target=(hf,lf,tf) if flip else (h,l,t)
            lab=y[ids].flip(-1) if flip else y[ids]
            z=model(hi[ids].float(),lo[ids].float())
            near=1+5*F.max_pool2d(lab,7,1,3)
            kd=F.binary_cross_entropy_with_logits(z/2,(target[ids]/2).sigmoid(),reduction="none")
            loss=base.recipe.loss(z,lab)+.7*(near*kd).sum()/near.sum()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        schedule.step()
    with torch.no_grad():
        z=torch.cat([model(h[i:i+32].float(),l[i:i+32].float()) for i in range(1024,len(h),32)])
        early=counts(z,y[1024:]);full=counts(t[1024:],y[1024:])
        desc=[]
        for chunk in l[1024:].split(32):
            f=chunk.float()
            desc.append(torch.cat((f.mean((2,3)),f.square().mean((2,3))),1).cpu().numpy())
        desc=np.concatenate(desc).astype("f8")
    # Gate predicts change in global Dice numerator after accounting for foreground size.
    local=desc[:256]
    mu=local.mean(0);std=np.maximum(local.std(0),.0001)
    xx=(local-mu)/std
    d=(early[:256]-full[:256]).astype("f8")
    target=d[:,0]-dice(full[:256])*d[:,1]
    coef=np.linalg.solve(xx.T@xx+128*np.eye(xx.shape[1]),xx.T@(target-target.mean()))
    w=coef/std;b=target.mean()-mu@w
    g=desc[256:]@w+b
    cuts={str(p):float(np.quantile(g,1-p/100)) for p in (10,25,50)}
    e=early[256:];f=full[256:]
    rows={n:dict(dice=dice(np.where((g>=v)[:,None],e,f)),exits=int((g>=v).sum()),threshold=v) for n,v in cuts.items()}
    baseline=dice(f)
    # Largest tested coverage whose calibration loss is at most 0.001.
    ok=[n for n in cuts if rows[n]["dice"]>=baseline-.001]
    chosen=max(ok,key=int) if ok else None
    torch.save(dict(head={k:v.detach().cpu() for k,v in model.state_dict().items()},w=torch.tensor(w,dtype=torch.float32),b=float(b),cuts=cuts),out/"exit.pt")
    report=dict(seed=47219,split={"head":[0,1024],"gate":[1024,1280],"cal":[1280,1440],"audit":[1440,1600]},cal_baseline=baseline,cal_early=dice(e),rows=rows,chosen=chosen)
    (out/"fit.json").write_text(json.dumps(report,indent=2))
    print("DONE",report,flush=True)
if __name__=="__main__":main()
