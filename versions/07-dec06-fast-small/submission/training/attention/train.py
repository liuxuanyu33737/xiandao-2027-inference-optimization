"""Paired two-view MaxUp on the deployed width-16 U-Net and spatial correction."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT=Path.cwd()
BASE=ROOT/"outputs/slurm-1186392/neighbor/checked/submission"
ASSETS=BASE/"training/mirror_stream"
if (Path(__file__).resolve().parent.parent/"mirror_stream/initial-folded.pt").is_file():
    ASSETS=Path(__file__).resolve().parent.parent/"mirror_stream"
sys.path.insert(0,str(ASSETS))
import recipe

SEEDS=(27219,37219)
ARMS=("mean","maxup")
EPOCHS=24
class Head(nn.Module):
    def __init__(self,point):
        super().__init__()
        self.point=point
        self.spatial=nn.Conv2d(16,1,3,padding=1)
        readout=torch.load(ASSETS/"readout.pt",map_location="cpu",weights_only=True)
        assert readout["kind"]=="neighbor"
        with torch.no_grad():
            self.spatial.weight.copy_(readout["model"]["weight"]*readout["mix"])
            self.spatial.bias.copy_(readout["model"]["bias"]*readout["mix"]-readout["offset"])
        self.spatial.requires_grad_(False)
    def forward(self,x):
        return self.point(x)+self.spatial(x)

def model():
    m=recipe.Net(False,2,False,16)
    m.load_state_dict(torch.load(ASSETS/"initial-folded.pt",map_location="cpu",weights_only=True))
    m.head=Head(m.head)
    return m.cuda()

def export(m):
    return {k.replace("head.point.","head."):v.detach().cpu().clone() for k,v in m.state_dict().items() if not k.startswith("head.spatial.")}

def data():
    raw=np.load("data/data.npy",mmap_mode="r")[:1440].astype("f8")
    raw-=raw.mean((1,2),keepdims=True)
    sd=raw.std((1,2),keepdims=True)
    np.divide(raw,sd,out=raw,where=sd!=0)
    x=torch.from_numpy(raw.astype("f4")[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1440].astype("f4")[:,None]).cuda()
    return x,y

def view(x,y,rng):
    n=len(x)
    theta=torch.zeros(n,2,3,device=x.device)
    theta[:,0,0]=torch.where(torch.rand(n,device=x.device,generator=rng)<.5,-1.,1.)
    theta[:,1,1]=1
    theta[:,:,2]=torch.randint(-7,8,(n,2),device=x.device,generator=rng)*(2./128)
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    pair=F.grid_sample(torch.cat((x,y),1),grid,mode="nearest",padding_mode="reflection",align_corners=False)
    image,label=pair.chunk(2,1)
    noise=torch.randn(image.shape,device=x.device,generator=rng)
    noise_scale=.035*torch.rand((n,1,1,1),device=x.device,generator=rng)
    return image+noise*noise_scale,label

def image_loss(z,y):
    z=z.float()
    dims=(1,2,3)
    p=z.sigmoid()
    b=F.binary_cross_entropy_with_logits(z,y,reduction="none")
    pt=torch.where(y>.5,p,1-p)
    pixel=.5*(b+b*(1-pt).square()).mean(dims)
    overlap=(2*(p*y).sum(dims)+1)/(p.sum(dims)+y.sum(dims)+1)
    return pixel+1.5*(1-overlap)

def train(x,y,seed,arm,out):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=torch.Generator(device="cuda").manual_seed(seed+17)
    net=model()
    opt=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.000025,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.000003)
    scaler=torch.amp.GradScaler("cuda")
    best=-1
    rows=[]
    fingerprints=[]
    for ep in range(1,EPOCHS+1):
        net.train()
        order=torch.randperm(1280,device="cuda",generator=rng)
        selected=total=0
        for batch,ids in enumerate(order.split(24)):
            xa,ya=view(x[ids],y[ids],rng)
            xb,yb=view(x[ids],y[ids],rng)
            if batch==0:
                h=hashlib.sha256()
                for tensor in (ids,xa[:1],ya[:1],xb[:1],yb[:1]):h.update(tensor.contiguous().cpu().numpy().tobytes())
                fingerprints.append(h.hexdigest())
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                a,b=net(torch.cat((xa,xb))).chunk(2)
            losses=torch.stack((image_loss(a,ya),image_loss(b,yb)),1)
            hardest,indices=losses.max(1)
            objective=(hardest if arm=="maxup" else losses.mean(1)).mean()
            selected+=int(indices.sum())
            total+=len(ids)
            scaler.scale(objective).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if ep not in (2,6,12,18,24):continue
        metrics=recipe.evaluate(net,x[1280:1440],y[1280:1440],thresholds=(.5,))["0.50"]
        q=metrics["dice"]
        rows.append(dict(epoch=ep,cal=q,harder_second_fraction=selected/total))
        if q>best:
            best=q
            torch.save({"model":export(net),"epoch":ep,"cal":q},out/f"{seed}-{arm}.pt")
        print(seed,arm,ep,round(q,6),flush=True)
    return dict(history=rows,paired_views=fingerprints)

def main():
    assert Path.cwd().name=="lxy" and os.environ.get("SLURM_JOB_ID")
    out=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"maxup"
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    x,y=data()
    result={}
    for seed in SEEDS:
        result[seed]={arm:train(x,y,seed,arm,out) for arm in ARMS}
        assert result[seed]["mean"]["paired_views"]==result[seed]["maxup"]["paired_views"]
        (out/"training.json").write_text(json.dumps(result,indent=2))
    print("DONE",flush=True)
if __name__=="__main__":main()
