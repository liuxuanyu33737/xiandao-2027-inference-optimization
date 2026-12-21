"""Distill the selected stronger teacher into the deployed 112-channel student, with trainable BN."""
import os,sys,json,copy,math,time,importlib.util
from pathlib import Path
import torch,numpy as np
from torch import nn
import torch.nn.functional as F
spec=importlib.util.spec_from_file_location("loss_trial",Path("experiments/loss_20261122/fit.py").resolve())
trial=importlib.util.module_from_spec(spec);spec.loader.exec_module(trial)
from prune_fit import base
TEACHER=Path("outputs/slurm-1194684/teacher/results.json")
STAGES=("enc1","enc2","enc3","bridge","dec3","dec2","dec1")
def make_student():
    net=trial.make_net().eval().requires_grad_(False)
    for fn in net.bridge._forward_hooks.values():
        for cell in getattr(fn,"__closure__",None) or ():
            adapter=cell.cell_contents
            if isinstance(adapter,nn.Module):adapter.requires_grad_(False)
    return net
def fold(net):
    state={}
    for name in STAGES:
        seq=getattr(net,name)
        for ci,bi,oi in ((0,1,0),(3,4,2)):
            conv,bn=seq[ci],seq[bi];scale=bn.weight/(bn.running_var+bn.eps).sqrt()
            state[f"{name}.{oi}.weight"]=(conv.weight*scale[:,None,None,None]).detach().cpu().clone()
            state[f"{name}.{oi}.bias"]=((conv.bias-bn.running_mean)*scale+bn.bias).detach().cpu().clone()
    state["head.weight"]=net.head.point.weight.detach().cpu().clone()
    state["head.bias"]=net.head.point.bias.detach().cpu().clone()
    return state
@torch.no_grad()
def convert(x):
    net=make_student();stats={};hooks=[]
    def capture(key):
        def hook(m,i,o):
            a=o.detach().float();s=a.sum((0,2,3)).double();ss=a.square().sum((0,2,3)).double();n=a.numel()//a.shape[1]
            old=stats.get(key)
            stats[key]=(s,ss,n) if old is None else (old[0]+s,old[1]+ss,old[2]+n)
        return hook
    for name in STAGES:
        for i in (0,2):hooks.append(getattr(net,name)[i].register_forward_hook(capture((name,i))))
    for b in x[:1280].split(32):net(b)
    for h in hooks:h.remove()
    before=net(x[1280:1282]).clone()
    for name in STAGES:
        seq=getattr(net,name);old=list(seq.children());seq._modules.clear()
        for ci,i in enumerate((0,2)):
            conv=old[i];s,ss,n=stats[(name,i)];mu=(s/n).float();var=(ss/n-(s/n).square()).clamp_min(1.e-6).float()
            bn=nn.BatchNorm2d(conv.out_channels).cuda()
            bn.running_mean.copy_(mu);bn.running_var.copy_(var);bn.weight.copy_((var+bn.eps).sqrt());bn.bias.copy_(mu)
            seq.add_module(str(ci*3),conv);seq.add_module(str(ci*3+1),bn);seq.add_module(str(ci*3+2),old[i+1])
    net.eval()
    torch.testing.assert_close(before,net(x[1280:1282]),atol=.003,rtol=.0003)
    return net
@torch.no_grad()
def refresh(net,x):
    saved=[]
    for m in net.modules():
        if isinstance(m,nn.BatchNorm2d):
            saved.append((m,m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone(),m.momentum))
            m.reset_running_stats();m.momentum=None
    net.train()
    for b in x[:1280].split(32):net(b)
    net.eval()
    return saved
@torch.no_grad()
def assess(net,x,y):
    n=d=0
    for i in range(1280,1440,32):
        p=net(x[i:i+32])>0;t=y[i:i+32].bool();n+=2*int((p&t).sum());d+=int(p.sum()+t.sum())
    return n/d
def main():
    out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"student";out.mkdir(parents=True)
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
    soft=soft.half()
    initial=convert(x)
    initial_state={k:v.detach().cpu().clone() for k,v in initial.state_dict().items()}
    reference=assess(initial,x,y);del initial
    rows=[]
    def run(name,kd_weight,seed,epochs=80):
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        rng=torch.Generator(device="cuda").manual_seed(seed+19)
        net=make_student()
        # Reuse the same BN-converted architecture and calibrated identity initialization.
        for stage in STAGES:
            seq=getattr(net,stage);old=list(seq.children());seq._modules.clear()
            for ci,i in enumerate((0,2)):
                seq.add_module(str(ci*3),old[i]);seq.add_module(str(ci*3+1),nn.BatchNorm2d(old[i].out_channels).cuda());seq.add_module(str(ci*3+2),old[i+1])
        net.load_state_dict(initial_state)
        for stage in STAGES:getattr(net,stage).requires_grad_(True)
        net.head.point.requires_grad_(True)
        aux=nn.ModuleList((nn.Conv2d(64,1,1),nn.Conv2d(32,1,1))).cuda()
        with torch.no_grad():
            for head,side in zip(aux,(32,64)):
                probability=float(F.adaptive_max_pool2d(y[:1280],(side,side)).mean().clamp(.0001,.9999))
                head.weight.zero_();head.bias.fill_(math.log(probability/(1-probability)))
        captures={}
        hooks=[net.dec3.register_forward_hook(lambda m,i,o:captures.update(a=o)),net.dec2.register_forward_hook(lambda m,i,o:captures.update(b=o))]
        opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad]+list(aux.parameters()),lr=.00015,weight_decay=.0001)
        scaler=torch.amp.GradScaler("cuda")
        ema={k:v.detach().clone() for k,v in net.state_dict().items()}
        best=-1.;history=[];start=time.perf_counter()
        for ep in range(1,epochs+1):
            rate=.000015+.5*(.00015-.000015)*(1+math.cos(math.pi*ep/epochs))
            if ep<=5:rate*=ep/5
            for g in opt.param_groups:g["lr"]=rate
            net.train()
            for ids in torch.randperm(1280,device="cuda",generator=rng).split(32):
                bx,by,bt=x[ids],y[ids],soft[ids].float()
                if torch.rand((),device="cuda",generator=rng).item()<.5:bx,by,bt=bx.flip(-1),by.flip(-1),bt.flip(-1)
                dx,dy=torch.randint(-5,6,(2,),device="cuda",generator=rng).tolist()
                pair=F.pad(torch.cat((bx,by,bt),1),(5,5,5,5),mode="reflect")
                bx,by,bt=pair[:,:,5+dy:133+dy,5+dx:133+dx].chunk(3,1)
                with torch.autocast("cuda",dtype=torch.float16):
                    z=net(bx);heads=(aux[0](captures.pop("a")),aux[1](captures.pop("b")))
                z=z.float();loss=base.recipe.loss(z,by)
                for a in heads:
                    target=F.adaptive_max_pool2d(by,a.shape[-2:]);p=a.float().sigmoid()
                    loss=loss+.1*(F.binary_cross_entropy_with_logits(a.float(),target)+1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1))
                near=1+4*F.max_pool2d(by,5,1,2)
                kd=F.binary_cross_entropy_with_logits(z/2,(bt/2).sigmoid(),reduction="none")
                loss=loss+kd_weight*min(1.,ep/10)*4*(near*kd).sum()/near.sum()
                opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.step(opt);scaler.update()
                with torch.no_grad():
                    for key,value in net.state_dict().items():
                        if value.dtype.is_floating_point:ema[key].mul_(.99).add_(value,alpha=.01)
                        else:ema[key].copy_(value)
            if ep not in (1,5,10,20,40,60,80):continue
            current={k:v.detach().clone() for k,v in net.state_dict().items()}
            for kind in ("raw","ema"):
                net.load_state_dict(current if kind=="raw" else ema)
                saved=refresh(net,x);q=assess(net,x,y);history.append(dict(epoch=ep,kind=kind,cal=q))
                if q>best:
                    best=q;torch.save(dict(model=fold(net),epoch=ep,kind=kind,cal=q,kd=kd_weight,seed=seed,plan={"bridge":112},teacher=teacher["chosen"]),out/(name+".pt"))
                for m,mean,var,n,momentum in saved:
                    m.running_mean.copy_(mean);m.running_var.copy_(var);m.num_batches_tracked.copy_(n);m.momentum=momentum
            net.load_state_dict(current)
            print("STUDENT",name,ep,best,q,flush=True)
        for h in hooks:h.remove()
        result=dict(name=name,kd=kd_weight,seed=seed,best_cal=best,curve=history,seconds=time.perf_counter()-start,checkpoint=str(out/(name+".pt")))
        rows.append(result);(out/"progress.json").write_text(json.dumps(rows,indent=2))
        return result
    run("control",0.,213137)
    run("kd03",.3,213137)
    run("kd10",1.,213137)
    best=max(rows[1:],key=lambda r:r["best_cal"])
    if best["best_cal"]>reference+.0005:run("repeat_"+best["name"],best["kd"],224137)
    report=dict(teacher=teacher,initial_full_cal=reference,rows=rows,chosen=max(rows,key=lambda r:r["best_cal"])["name"],train=[0,1280],cal=[1280,1440],audit=[1440,1600],note="BN added only for training and folded before inference. Current attention/spatial readout frozen. Auxiliary heads training-only. Candidate calibration uses full forward; deployment also checks the legacy Early Exit mode.")
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",report["chosen"],{r["name"]:r["best_cal"] for r in rows},flush=True)
if __name__=="__main__":main()
