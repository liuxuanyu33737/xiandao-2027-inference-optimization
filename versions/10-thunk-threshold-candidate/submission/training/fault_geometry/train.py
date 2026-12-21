"""Compare geometric supervision with preserving the training image sampling grid."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "tricks_review_20261121"))
import recipe

def augment(x, y, native, epoch_step):
    if torch.rand(()).item() < .5:
        x,y=x.flip(-1),y.flip(-1)
    n=len(x)
    theta=torch.zeros(n,2,3,device=x.device)
    if native and epoch_step % 4 != 0:
        # Whole-pixel shifts preserve the exact trace width and waveform.
        theta[:,0,0]=theta[:,1,1]=1.
        theta[:,:,2]=torch.randint(-8,9,(n,2),device=x.device)*(2./128)
        grid=F.affine_grid(theta,x.shape,align_corners=False)
        x=F.grid_sample(x,grid,mode="nearest",align_corners=False,padding_mode="reflection")
        y=F.grid_sample(y,grid,mode="nearest",align_corners=False,padding_mode="reflection")
    else:
        angle=(torch.rand(n,device=x.device)*2-1)*.2
        scale=.85+.3*torch.rand(n,device=x.device)
        theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
        theta[:,0,1]=-angle.sin()*scale
        theta[:,1,0]=angle.sin()*scale
        theta[:,:,2]=(torch.rand(n,2,device=x.device)*2-1)*.1
        grid=F.affine_grid(theta,x.shape,align_corners=False)
        x=F.grid_sample(x,grid,align_corners=False)
        y=F.grid_sample(y,grid,mode="nearest",align_corners=False)
    return x+torch.randn_like(x)*(.02*torch.rand(()).item()),y

def train(args,arm,x,y,initial,root):
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    net=recipe.Net(True,2,True,args.width).cuda()
    net.load_state_dict(initial["unfolded"])
    folded=recipe.Net(False,2,False,args.width).cuda()
    # Auxiliary channels predict whether the nearest portion of a trace lies
    # in each neighboring strip and whether it is within a 2/4 pixel radius.
    aux=nn.Conv2d(args.width,6,1).cuda()
    activation={}
    def capture(_,inputs):
        activation["features"]=inputs[0]
    handle=net.head.register_forward_pre_hook(capture)
    optimizer=torch.optim.AdamW(list(net.parameters())+list(aux.parameters()),lr=.00018,weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.epochs,eta_min=.000015)
    scaler=torch.amp.GradScaler("cuda")
    dest=root/arm
    dest.mkdir()
    best=-1.
    hist=[]
    for ep in range(1,args.epochs+1):
        net.train()
        order=torch.randperm(1280,device="cuda")
        for i in range(0,1280,32):
            ids=order[i:i+32]
            bx,by=augment(x[ids],y[ids],arm!="control",i//32)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                main,heads=net(bx,aux=True)
                geometry=aux(activation["features"]) if arm=="geometry" else None
            objective=recipe.loss(main,by)
            for head in heads:
                t=F.adaptive_max_pool2d(by,head.shape[-2:])
                z=head.float()
                p=z.sigmoid()
                objective+=.25*(F.binary_cross_entropy_with_logits(z,t)+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1))
            if geometry is not None:
                near=F.max_pool2d(by,5,1,2)
                around=F.max_pool2d(by,9,1,4)
                # Each strip extends outwards up to four pixels from a location.
                horiz=F.max_pool2d(F.pad(by,(4,4,0,0)),(1,4),1)
                vert=F.max_pool2d(F.pad(by,(0,0,4,4)),(4,1),1)
                target=torch.cat([near,around,horiz[:,:,:,:128],horiz[:,:,:,5:133],vert[:,:,:128],vert[:,:,5:133]],1)
                z=geometry.float()
                p=z.sigmoid()
                dice=(2*(p*target).sum((0,2,3))+1)/(p.sum((0,2,3))+target.sum((0,2,3))+1)
                objective+=.35*(F.binary_cross_entropy_with_logits(z,target)+1-dice.mean())
            scaler.scale(objective).backward()
            scaler.step(optimizer)
            scaler.update()
        schedule.step()
        if ep%5 and ep!=args.epochs:continue
        saved=recipe.refresh(net,x)
        folded.load_state_dict(recipe.fold(net))
        folded.eval()
        scores=recipe.evaluate(folded,x[1280:1440],y[1280:1440],thresholds=(.4,.5,.6))
        t=max(scores,key=lambda t:scores[t]["dice"])
        q=scores[t]["dice"]
        if q>best:
            best=q
            torch.save(dict(model={k:v.cpu() for k,v in folded.state_dict().items()},epoch=ep,threshold=float(t),calibration=q),dest/"best.pt")
        hist.append(dict(epoch=ep,scores=scores))
        (dest/"history.json").write_text(json.dumps(hist))
        print(args.width,arm,ep,round(q,6),round(best,6),flush=True)
        for m,mean,var,n,momentum in saved:
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)
            m.num_batches_tracked.copy_(n)
            m.momentum=momentum
    handle.remove()
    return best

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--width",type=int,default=16,choices=(16,32))
    a.add_argument("--epochs",type=int,default=40)
    a.add_argument("--seed",type=int,default=73317)
    a.add_argument("--arms",default="control,grid,geometry")
    args=a.parse_args()
    assert os.environ["SLURM_JOB_ID"]
    root=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"geometry"
    root.mkdir(parents=True)
    source=Path("outputs/slurm-1185584/article-new/hflip_only/best.pt" if args.width==16 else "outputs/slurm-1185161/tricks2/width32/best.pt")
    initial=torch.load(source,map_location="cpu",weights_only=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    # Training plus calibration only. Audit images are evaluated after locking.
    raw=np.load("data/data.npy",mmap_mode="r")[:1440].astype(np.float64)
    raw-=raw.mean((1,2),keepdims=True)
    sd=raw.std((1,2),keepdims=True)
    np.divide(raw,sd,out=raw,where=sd!=0)
    x=torch.from_numpy(raw.astype(np.float32)[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1440].astype("f4")[:,None]).cuda()
    scores={arm:train(args,arm,x,y,initial,root) for arm in args.arms.split(",")}
    result=dict(width=args.width,seed=args.seed,epochs=args.epochs,initial=str(source),calibration=scores,selected=max(scores,key=scores.get))
    (root/"selection.json").write_text(json.dumps(result,indent=2))
    print("DONE",result,flush=True)
if __name__=="__main__":
    main()
