"""Improve training-only teachers, selecting on calibration before reporting audit."""
import os,sys,json,copy,math,time,importlib.util
from pathlib import Path
import torch,numpy as np
from torch import nn
from widen import widen_teacher
import torch.nn.functional as F
spec=importlib.util.spec_from_file_location("teacher_recipe",Path("experiments/tricks_20261121/run.py").resolve())
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)
OLD32=Path("outputs/slurm-1185161/tricks2/width32/best.pt")
OLD24=Path("outputs/slurm-1185161/tricks2/width24/best.pt")
def data():
    raw=np.load("data/data.npy",mmap_mode="r")[:1600].astype("f8")
    raw-=raw.mean((1,2),keepdims=True);sd=raw.std((1,2),keepdims=True);np.divide(raw,sd,out=raw,where=sd!=0)
    x=torch.from_numpy(raw.astype("f4")[:,None]).cuda()
    y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1600].astype("f4")[:,None]).cuda()
    return x,y
@torch.no_grad()
def predict(model,x,tta=True):
    result=[]
    for b in x.split(16):
        z=model(b).float()
        if tta:z=.5*(z+model(b.flip(-1)).float().flip(-1))
        result.append(z.cpu())
    return torch.cat(result)
def metric(z,y):
    p=z>0;t=y.bool();tp=int((p&t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum())
    return dict(dice=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn))
def main():
    out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"teacher";out.mkdir(parents=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    x,y=data();previous=json.loads(Path("outputs/slurm-1194599/teacher/results.json").read_text())
    rows=previous["curves"];paths={k:Path(v) for k,v in previous["checkpoints"].items()}
    arms=(dict(name="widen48",width=48,epochs=120,lr=.0001,seed=193137,initial="net2wider32"),)
    for arm in arms:
        torch.manual_seed(arm["seed"]);torch.cuda.manual_seed_all(arm["seed"])
        rng=torch.Generator(device="cuda").manual_seed(arm["seed"]+7)
        net=widen_teacher(arm["seed"])
        ema=copy.deepcopy(net).eval().requires_grad_(False)
        folded=recipe.Net(False,2,False,arm["width"]).cuda().eval()
        opt=torch.optim.AdamW(net.parameters(),lr=arm["lr"],weight_decay=.0001)
        scaler=torch.amp.GradScaler("cuda")
        best=-1.;history=[];start=time.perf_counter();dest=out/(arm["name"]+".pt")
        for ep in range(1,arm["epochs"]+1):
            rate=arm["lr"]*(.1+.9*.5*(1+math.cos(math.pi*max(0,ep-5)/max(1,arm["epochs"]-5))))
            if ep<=5:rate=arm["lr"]*ep/5
            for g in opt.param_groups:g["lr"]=rate
            net.train()
            for ids in torch.randperm(1280,device="cuda",generator=rng).split(32):
                bx,by=x[ids],y[ids]
                if torch.rand((),device="cuda",generator=rng).item()<.5:bx,by=bx.flip(-1),by.flip(-1)
                if torch.rand((),device="cuda",generator=rng).item()<.5:bx,by=bx.flip(-2),by.flip(-2)
                angle=(torch.rand(len(bx),device="cuda",generator=rng)*2-1)*.2
                scale=.85+.3*torch.rand(len(bx),device="cuda",generator=rng)
                theta=torch.zeros(len(bx),2,3,device="cuda")
                theta[:,0,0]=theta[:,1,1]=angle.cos()*scale
                theta[:,0,1]=-angle.sin()*scale;theta[:,1,0]=angle.sin()*scale
                theta[:,:,2]=(torch.rand(len(bx),2,device="cuda",generator=rng)*2-1)*.1
                grid=F.affine_grid(theta,bx.shape,align_corners=False)
                bx=F.grid_sample(bx,grid,align_corners=False)
                by=F.grid_sample(by,grid,mode="nearest",align_corners=False)
                bx=bx+torch.randn(bx.shape,device="cuda",generator=rng)*(.02*torch.rand((),device="cuda",generator=rng))
                with torch.autocast("cuda",dtype=torch.float16):z,aux=net(bx,aux=True)
                loss=recipe.loss(z,by)
                for a in aux:
                    target=F.adaptive_max_pool2d(by,a.shape[-2:]);p=a.float().sigmoid()
                    loss=loss+.2*(F.binary_cross_entropy_with_logits(a.float(),target)+1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1))
                opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.step(opt);scaler.update()
                with torch.no_grad():
                    current_state=net.state_dict()
                    for key,value in ema.state_dict().items():
                        current=current_state[key]
                        if value.dtype.is_floating_point:value.mul_(.995).add_(current,alpha=.005)
                        else:value.copy_(current)
            if ep not in (1,5,10) and ep%20:continue
            for kind,source in (("raw",net),("ema",ema)):
                saved=recipe.refresh(source,x)
                folded.load_state_dict(recipe.fold(source));folded.eval()
                pred=predict(folded,x[1280:1440]);q=metric(pred,y[1280:1440].cpu())["dice"]
                row=dict(epoch=ep,kind=kind,cal=q,seconds=time.perf_counter()-start);history.append(row)
                if q>best:
                    best=q
                    torch.save(dict(model={k:v.detach().cpu().clone() for k,v in folded.state_dict().items()},unfolded={k:v.detach().cpu().clone() for k,v in source.state_dict().items()},width=arm["width"],epoch=ep,kind=kind,cal=q,seed=arm["seed"]),dest)
                for m,mean,var,n,momentum in saved:
                    m.running_mean.copy_(mean);m.running_var.copy_(var);m.num_batches_tracked.copy_(n);m.momentum=momentum
                print("TEACHER",arm["name"],ep,kind,q,best,flush=True)
            rows[arm["name"]]=history
            (out/"progress.json").write_text(json.dumps(rows,indent=2))
        paths[arm["name"]]=dest
        del net,ema,folded,opt,scaler
    predictions={}
    for name,path in paths.items():
        ck=torch.load(path,map_location="cpu",weights_only=False)
        width=ck.get("width",24 if name=="old24" else 32)
        net=recipe.Net(False,2,False,width).cuda().eval();net.load_state_dict(ck["model"])
        predictions[name]=predict(net,x[1280:])
        np.save(out/(name+"-logits320.npy"),predictions[name].numpy())
        del net
    import itertools
    combos={n:{n:1.} for n in predictions}
    for k in (2,3):
        for members in itertools.combinations(predictions,k):
            combos["+".join(members)]={n:1/k for n in members}
    combos["all_models"]={n:1/len(predictions) for n in predictions}
    metrics={}
    for name,weights in combos.items():
        z=sum(predictions[k]*w for k,w in weights.items());target=y[1280:].cpu()
        metrics[name]=dict(cal=metric(z[:160],target[:160]),audit=metric(z[160:],target[160:]),all320=metric(z,target))
    chosen=max(metrics,key=lambda n:metrics[n]["cal"]["dice"])
    report=dict(chosen=chosen,ensemble=combos[chosen],ensembles=combos,metrics=metrics,checkpoints={n:str(p) for n,p in paths.items()},curves=rows,train=[0,1280],cal=[1280,1440],audit=[1440,1600],threshold=.5,note="The widen48 candidate uses function-preserving expansion from old32 and the original strong geometric augmentation. All teacher inference uses horizontal-flip logit averaging. Selection on calibration only. Public audit reused in prior rounds.")
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",chosen,{n:m["all320"]["dice"] for n,m in metrics.items()},flush=True)
if __name__=="__main__":main()
