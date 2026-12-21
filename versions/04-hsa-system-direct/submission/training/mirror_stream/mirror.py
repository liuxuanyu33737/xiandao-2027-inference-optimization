"""Train a single-pass, width-16 student from the current folded checkpoint."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"tricks_review_20261121"))
import recipe

LAYERS=[f"{s}.{i}" for s in ("enc1","enc2","enc3","bridge","dec3","dec2","dec1") for i in (0,2)]+["head"]
KEYS=[f"{s}.{p}" for s in LAYERS for p in ("weight","bias")]

def initial():
    if (HERE/"initial-folded.pt").exists():
        return torch.load(HERE/"initial-folded.pt",weights_only=True)
    rawdir=Path("outputs/slurm-1185714/new-native")
    get=lambda n:np.fromfile(rawdir/n/"submission/weights/model.bin","<f4").astype("f8")
    base=(.75*get("hflip_only")+.25*get("dropout")).astype("f4")
    base[-1]-=math.log(.6/.4)
    grid=torch.load("outputs/slurm-1186019/geometry/grid/best.pt",weights_only=True)
    vector=np.concatenate([grid["model"][k].numpy().ravel() for k in KEYS])
    t=grid["threshold"]
    vector[-1]-=math.log(t/(1-t))
    joined=.5*base+.5*vector
    result={}
    pos=0
    for k in KEYS:
        sample=grid["model"][k]
        result[k]=torch.from_numpy(joined[pos:pos+sample.numel()].reshape(sample.shape).copy())
        pos+=sample.numel()
    return result

def train(arm,x,y,soft,root):
    torch.manual_seed(86213)
    torch.cuda.manual_seed_all(86213)
    net=recipe.Net(False,2,False,16).cuda()
    base={k:v.cuda() for k,v in initial().items()}
    net.load_state_dict(base)
    evaluator=recipe.Net(False,2,False,16).cuda().eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.000035,weight_decay=.0001)
    epochs=32
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0000035)
    scaler=torch.amp.GradScaler("cuda")
    best=0.
    history=[]
    for epoch in range(1,epochs+1):
        net.train()
        for indexes in torch.randperm(1280,device="cuda").split(24):
            source=torch.cat((x[indexes],y[indexes],soft[indexes]),1)
            dx,dy=torch.randint(-6,7,(2,)).tolist()
            source=F.pad(source,(6,6,6,6),mode="reflect")[:,:,6+dy:134+dy,6+dx:134+dx]
            if torch.rand(()).item()<.5:source=source.flip(-1)
            image,truth,target=source.chunk(3,1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                logits=net(torch.cat((image,image.flip(-1)))).float()
            left,right=logits.chunk(2)
            right=right.flip(-1)
            objective=.5*(recipe.loss(left,truth)+recipe.loss(right,truth))
            if arm=="mirror_teacher":
                near=1+3*F.max_pool2d(truth,7,1,3)
                target_prob=(target/2).sigmoid()
                teacher_loss=.5*(F.binary_cross_entropy_with_logits(left/2,target_prob,reduction="none")
                                +F.binary_cross_entropy_with_logits(right/2,target_prob,reduction="none"))
                consistency=((left/2).sigmoid()-(right/2).sigmoid()).square()
                objective+=(near*(1.2*teacher_loss+.4*consistency)).sum()/near.sum()
            scaler.scale(objective).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        if epoch not in (4,8,16,24,32):continue
        for mix in (.35,.75,1.):
            updated={k:torch.lerp(base[k],v,mix) for k,v in net.state_dict().items()}
            evaluator.load_state_dict(updated)
            scores=recipe.evaluate(evaluator,x[1280:1440],y[1280:1440],thresholds=(.45,.50,.55))
            t=max(scores,key=lambda k:scores[k]["dice"])
            q=scores[t]["dice"]
            history.append(dict(epoch=epoch,mix=mix,t=float(t),q=q))
            if q>best:
                best=q
                torch.save(dict(model={k:v.cpu() for k,v in updated.items()},threshold=float(t),cal=q,epoch=epoch,mix=mix),root/(arm+".pt"))
        print(arm,epoch,best,flush=True)
    (root/(arm+".json")).write_text(json.dumps(history,indent=2))

def main():
    root=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"mirror"
    root.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    data=np.load("data/data.npy",mmap_mode="r")[:1440].astype("f8")
    data-=data.mean((1,2),keepdims=True)
    s=data.std((1,2),keepdims=True)
    np.divide(data,s,out=data,where=s!=0)
    x=torch.from_numpy(data.astype("f4")[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1440].astype("f4")[:,None]).cuda()
    soft=torch.zeros_like(x[:1280])
    with torch.inference_mode():
        for w in (24,32):
            m=recipe.Net(False,2,False,w).cuda().eval()
            m.load_state_dict(torch.load(f"outputs/slurm-1185161/tricks2/width{w}/best.pt",weights_only=False,map_location="cpu")["model"])
            for i in range(0,1280,32):
                b=x[i:i+32]
                soft[i:i+32]+=.25*(m(b)+m(b.flip(-1)).flip(-1))
    for arm in ("paired_control","mirror_teacher"):
        train(arm,x,y,soft,root)
    print("DONE",flush=True)
if __name__=="__main__":
    main()
