"""Fit inexpensive segmentation readouts on frozen, full-resolution features."""
import json,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import mirror
from mirror import recipe

def delta(model,feature,kind):
    z=model(feature)
    if kind=="phase":
        # Choose the channel corresponding to this pixel's 2x2 pooling phase.
        n,_,h,w=z.shape
        planes=z.reshape(n,4,h//2,2,w//2,2)
        z=torch.stack([planes[:,p,:,p//2,:,p%2] for p in range(4)],dim=1)
        z=F.pixel_shuffle(z,2)
    return z
def main():
    out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"readout"
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    net=recipe.Net(False,2,False,16).cuda().eval()
    net.load_state_dict(mirror.initial())
    raw=np.load("data/data.npy",mmap_mode="r")[:1440].astype("f8")
    raw-=raw.mean((1,2),keepdims=True)
    sd=raw.std((1,2),keepdims=True)
    np.divide(raw,sd,out=raw,where=sd!=0)
    x=torch.from_numpy(raw.astype("f4")[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1440].astype("f4")[:,None]).cuda()
    feats=[]
    with torch.no_grad():
        head=net.head
        net.head=nn.Identity()
        for b in x.split(16):feats.append(net(b).half())
        features=torch.cat(feats)
        del feats
        base=torch.cat([head(b.float()) for b in features.split(16)])
    def assess(model,kind,mix,t):
        tp=fp=fn=0
        with torch.no_grad():
            for i in range(1280,1440,32):
                z=base[i:i+32]+mix*delta(model,features[i:i+32].float(),kind)
                p=z>t
                target=y[i:i+32].bool()
                tp+=int((p&target).sum());fp+=int((p&~target).sum());fn+=int((~p&target).sum())
        return 2*tp/(2*tp+fp+fn)
    rows={}
    for kind in ("point","phase","neighbor"):
        torch.manual_seed(97231)
        torch.cuda.manual_seed_all(97231)
        side=3 if kind=="neighbor" else 1
        model=nn.Conv2d(16,4 if kind=="phase" else 1,side,padding=side//2).cuda()
        nn.init.zeros_(model.weight);nn.init.zeros_(model.bias)
        opt=torch.optim.AdamW(model.parameters(),lr=.0006 if side==3 else .002,weight_decay=.002)
        epochs=28
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00006)
        best=-1.
        for ep in range(1,epochs+1):
            for ids in torch.randperm(1280,device="cuda").split(32):
                pred=delta(model,features[ids].float(),kind)
                z=base[ids]+pred
                target=y[ids]
                objective=recipe.loss(z,target)+.003*pred.square().mean()
                opt.zero_grad(set_to_none=True)
                objective.backward()
                opt.step()
            sch.step()
            if ep not in (2,5,12,20,28):continue
            for mix in (.35,.7,1.):
                for t in (-.15,0.,.15):
                    q=assess(model,kind,mix,t)
                    if q>best:
                        best=q
                        row=dict(kind=kind,calibration=q,epoch=ep,mix=mix,offset=t)
                        torch.save(dict(**row,model={k:v.cpu() for k,v in model.state_dict().items()}),out/(kind+".pt"))
                        rows[kind]=row
            print(kind,ep,best,flush=True)
    (out/"results.json").write_text(json.dumps(rows,indent=2))
    print("DONE",rows,flush=True)
if __name__=="__main__":main()
