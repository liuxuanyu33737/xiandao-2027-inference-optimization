"""Single-pass U-Net with a phase-specific, pointwise subpixel decoder."""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"tricks_review_20261121"))
import recipe

class Light(nn.Module):
    def __init__(self,bn):
        super().__init__()
        self.trunk=recipe.Net(bn,2,bn,16)
        del self.trunk.dec1,self.trunk.head
        if bn:
            del self.trunk.aux2,self.trunk.aux3
        self.low=nn.Conv2d(32,4,1)
        self.high=nn.Parameter(torch.zeros(4,16))
    def forward(self,x):
        m=self.trunk
        a=m.enc1(x)
        b=m.enc2(F.max_pool2d(a,2))
        c=m.enc3(F.max_pool2d(b,2))
        d=m.bridge(F.max_pool2d(c,2))
        e=m.dec3(torch.cat([F.interpolate(d,scale_factor=2.),c],1))
        f=m.dec2(torch.cat([F.interpolate(e,scale_factor=2.),b],1))
        n=len(x)
        phases=F.pixel_unshuffle(a,2).reshape(n,16,4,64,64)
        high=(phases*self.high.T.reshape(1,16,4,1,1)).sum(1)
        return F.pixel_shuffle(self.low(f)+high,2)

def fold(m):
    state={}
    for name in ("enc1","enc2","enc3","bridge","dec3","dec2"):
        seq=getattr(m.trunk,name)
        for ci,bi,oi in [(0,1,0),(3,4,2)]:
            conv,bn=seq[ci],seq[bi]
            scale=bn.weight/(bn.running_var+bn.eps).sqrt()
            prefix=f"trunk.{name}.{oi}."
            state[prefix+"weight"]=conv.weight*scale[:,None,None,None]
            state[prefix+"bias"]=(conv.bias-bn.running_mean)*scale+bn.bias
    state.update({"high":m.high,"low.weight":m.low.weight,"low.bias":m.low.bias})
    return {k:v.detach().cpu() for k,v in state.items()}

def main():
    root=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"light"
    root.mkdir(parents=True)
    torch.manual_seed(73317)
    torch.cuda.manual_seed_all(73317)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    raw=np.load("data/data.npy",mmap_mode="r")[:1440].astype(np.float64)
    raw-=raw.mean((1,2),keepdims=True)
    sd=raw.std((1,2),keepdims=True)
    np.divide(raw,sd,out=raw,where=sd!=0)
    x=torch.from_numpy(raw.astype("f4")[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1440].astype("f4")[:,None]).cuda()
    state=torch.load("outputs/slurm-1185584/article-new/hflip_only/best.pt",map_location="cpu",weights_only=False)
    m=Light(True).cuda()
    m.trunk.load_state_dict({k:state["unfolded"][k] for k in m.trunk.state_dict()})
    teacher=recipe.Net(False,2,False,32).cuda().eval()
    teacher.load_state_dict(torch.load("outputs/slurm-1185161/tricks2/width32/best.pt",map_location="cpu",weights_only=False)["model"])
    with torch.no_grad():
        soft=torch.cat([.5*(teacher(v)+teacher(v.flip(-1)).flip(-1)) for v in x[:1280].split(32)])
    del teacher
    opt=torch.optim.AdamW([{"params":m.trunk.parameters(),"lr":.00035},{"params":[m.high,*m.low.parameters()],"lr":.002}],weight_decay=.0001)
    epochs=90
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00003)
    scaler=torch.amp.GradScaler("cuda")
    best=-1.
    for ep in range(1,epochs+1):
        m.train()
        order=torch.randperm(1280,device="cuda")
        for idx in order.split(32):
            bx,by,bt=x[idx],y[idx],soft[idx]
            if torch.rand(()).item()<.5:
                bx,by,bt=bx.flip(-1),by.flip(-1),bt.flip(-1)
            dx,dy=torch.randint(-7,8,(2,)).tolist()
            v=F.pad(torch.cat([bx,by,bt],1),(7,7,7,7),mode="reflect")
            bx,by,bt=v[:,:,7+dy:135+dy,7+dx:135+dx].chunk(3,1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                z=m(bx)
            z=z.float()
            weight=1+5*F.max_pool2d(by,7,1,3)
            kd=F.binary_cross_entropy_with_logits(z/2,(bt/2).sigmoid(),reduction="none")
            loss=recipe.loss(z,by)+.7*(kd*weight).sum()/weight.sum()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        scheduler.step()
        if ep%10:continue
        saved=recipe.refresh(m,x)
        folded=Light(False).cuda().eval()
        folded.load_state_dict(fold(m))
        with torch.no_grad():torch.testing.assert_close(m(x[1280:1281]),folded(x[1280:1281]),atol=.002,rtol=.0003)
        scores=recipe.evaluate(folded,x[1280:1440],y[1280:1440],thresholds=(.4,.5,.6))
        t=max(scores,key=lambda k:scores[k]["dice"])
        q=scores[t]["dice"]
        if q>best:
            best=q
            torch.save(dict(model=fold(m),threshold=float(t),epoch=ep,calibration=q),root/"best.pt")
        for mod,mean,var,n,momentum in saved:
            mod.running_mean.copy_(mean)
            mod.running_var.copy_(var)
            mod.num_batches_tracked.copy_(n)
            mod.momentum=momentum
        print("light",ep,q,best,flush=True)
    print("DONE",best,flush=True)
if __name__=="__main__":
    main()
