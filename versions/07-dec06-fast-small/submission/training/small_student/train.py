from pathlib import Path
import os,json,time,math,copy,random,hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from models import *
H=Path(__file__).resolve().parent
OUT=(Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"small-train").resolve();OUT.mkdir(parents=True,exist_ok=True)
def state_cpu(n):return {k:v.detach().cpu().clone() for k,v in n.state_dict().items()}
def amap(z):
 a=F.interpolate(z.float().square().mean(1,keepdim=True),(128,128),mode="bilinear",align_corners=False)
 return F.normalize(a.flatten(1),dim=1).reshape_as(a)
def objective(z,y):
 p=z.sigmoid();b=F.binary_cross_entropy_with_logits(z,y,reduction="none");pt=torch.where(y>.5,p,1-p)
 return .5*b.mean()+.5*(b*(1-pt).square()).mean()+1.5*(1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1))
def main():
 torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 assert torch.cuda.device_count()==1
 raw=np.load("data/data.npy",mmap_mode="r")[:1600].astype("f8")
 raw-=raw.mean((1,2),keepdims=True);sd=raw.std((1,2),keepdims=True);np.divide(raw,sd,out=raw,where=sd!=0)
 x=torch.from_numpy(raw.astype("f4")[:,None]).cuda();y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1600].astype("f4")[:,None]).cuda();del raw
 t=teacher()
 tq=assess(t,x[1280:],y[1280:])["0.0"]
 assert abs(tq["dice"]-float(os.environ.get("SMALL_EXPECTED_TEACHER_DICE","0.6677028532571574")))<.003,tq
 g=grams(t,x);soft=[];features=[];feature_keys=["enc3.b","dec3.b","dec2.b"]
 with torch.no_grad():
  for flip in [0,1]:
   zs=[];ms=[]
   for b in x[:1280].split(32):
    z,f=t(b.flip(-1) if flip else b,True);zs.append(z.half());ms.append(torch.cat([amap(f[k]) for k in feature_keys],1).half())
   soft.append(torch.cat(zs));features.append(torch.cat(ms))
 print("TEACHER",tq,"params",parameter_count(t),flush=True)
 initial={}
 for name,widths in SPECS.items():
  torch.manual_seed(251125);torch.cuda.manual_seed_all(251125)
  net=initialize(t,widths,g);add_bn(net,x);net.eval()
  qnet=folded(net);q=assess(qnet,x[1280:1440],y[1280:1440])["0.0"]
  initial[name]=dict(state=state_cpu(net),parameters=parameter_count(qnet),initial_cal=q,widths=widths)
  print("INITIAL",name,"params",parameter_count(qnet),"cal",q["dice"],flush=True);del net,qnet
 del t,g
 reference=dict(torch_teacher=tq,deployed_dice=.6677028532571574,train=[0,1280],cal=[1280,1440],audit=[1440,1600],native_base=str(BASE))
 (OUT/"setup.json").write_text(json.dumps(dict(reference=reference,models={k:{a:b for a,b in v.items() if a!="state"} for k,v in initial.items()}),indent=2))
 arms=[("small13_kd","small13",.6),("small17_kd","small17",.6),("small16_deep_kd","small16_deep",.6),("small13_supervised","small13",0.)]
 requested=os.environ.get("SMALL_ARM")
 if requested:arms=[a for a in arms if a[0]==requested]
 result={}
 for name,spec,kd_weight in arms:
  name=name+os.environ.get("SMALL_SUFFIX","")
  seed=251125;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);rng=torch.Generator(device="cuda").manual_seed(seed+37)
  net=Net(SPECS[spec],bn=True).cuda();net.load_state_dict(initial[spec]["state"])
  aux=nn.ModuleList([nn.Conv2d(SPECS[spec][2],1,1),nn.Conv2d(SPECS[spec][1],1,1)]).cuda()
  for a,side in zip(aux,[32,64]):
   with torch.no_grad():
    p=F.adaptive_max_pool2d(y[:1280],(side,side)).mean().clamp(.0001,.9999);a.weight.zero_();a.bias.fill_(float(torch.log(p/(1-p))))
  opt=torch.optim.AdamW(list(net.parameters())+list(aux.parameters()),lr=.0005,weight_decay=.0001)
  scaler=torch.amp.GradScaler("cuda");ema={k:v.detach().clone() for k,v in net.state_dict().items()}
  best=-1.;history=[];started=time.perf_counter();epochs=int(os.environ.get("SMALL_EPOCHS","150"));dest=OUT/(name+".pt")
  def save_if(model,epoch,kind,cal):
   nonlocal best
   if cal["dice"]>best:
    best=cal["dice"];torch.save(dict(folded=state_cpu(model),train_state=state_cpu(net),widths=SPECS[spec],parameters=parameter_count(model),epoch=epoch,kind=kind,cal=cal,name=name,kd_weight=kd_weight,seed=seed),dest)
  qnet=folded(net);q=assess(qnet,x[1280:1440],y[1280:1440])["0.0"];save_if(qnet,0,"initial",q);del qnet
  for ep in range(1,epochs+1):
   lr=.00002+.5*(.0005-.00002)*(1+math.cos(math.pi*ep/epochs))
   if ep<=5:lr*=ep/5
   for pg in opt.param_groups:pg["lr"]=lr
   net.train();losses=[]
   for ids in torch.randperm(1280,device="cuda",generator=rng).split(32):
    flip=int(torch.rand((),device="cuda",generator=rng).item()<.5)
    bx=x[ids].flip(-1) if flip else x[ids];by=y[ids].flip(-1) if flip else y[ids]
    pair=torch.cat((bx,by,soft[flip][ids].float(),features[flip][ids].float()),1)
    dx,dy=torch.randint(-3,4,(2,),device="cuda",generator=rng).tolist();pair=F.pad(pair,(3,3,3,3),mode="reflect")[:,:,3+dy:131+dy,3+dx:131+dx]
    bx,by,bt,bm=pair[:,:1],pair[:,1:2],pair[:,2:3],pair[:,3:]
    with torch.autocast("cuda",dtype=torch.float16):
     z,f=net(bx,True);aa=[aux[0](f["dec3.b"]),aux[1](f["dec2.b"])]
    z=z.float();loss=objective(z,by)
    for v in aa:loss=loss+.1*objective(v.float(),F.adaptive_max_pool2d(by,v.shape[-2:]))
    if kd_weight:
     near=1+4*F.max_pool2d(by,5,1,2)
     kd=F.binary_cross_entropy_with_logits(z/2,(bt/2).sigmoid(),reduction="none")
     loss=loss+kd_weight*min(1,ep/10)*4*(near*kd).sum()/near.sum()
     for i,key in enumerate(feature_keys):
      a=amap(f[key]);b=F.normalize(bm[:,i:i+1].flatten(1),dim=1).reshape_as(a)
      loss=loss+.1*(a-b).square().flatten(1).sum(1).mean()
    assert torch.isfinite(loss).item(),(name,ep,float(loss))
    opt.zero_grad(set_to_none=True);scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(list(net.parameters())+list(aux.parameters()),5.);scaler.step(opt);scaler.update()
    with torch.no_grad():
     for key,v in net.state_dict().items():
      if v.is_floating_point():ema[key].mul_(.99).add_(v,alpha=.01)
      else:ema[key].copy_(v)
    losses.append(float(loss.detach()))
   if ep not in [1,5] and ep%10 and ep!=epochs:continue
   rawstate={k:v.detach().clone() for k,v in net.state_dict().items()}
   rows=[]
   for kind,s in [("raw",rawstate),("ema",ema)]:
    net.load_state_dict(s);saved=refresh(net,x);qnet=folded(net);q=assess(qnet,x[1280:1440],y[1280:1440])["0.0"];save_if(qnet,ep,kind,q)
    rows.append(dict(kind=kind,cal=q));restore(net,saved);del qnet
   net.load_state_dict(rawstate)
   history.append(dict(epoch=ep,loss=float(np.mean(losses)),lr=lr,rows=rows,best_cal=best))
   (OUT/"progress.json").write_text(json.dumps(dict(name=name,epoch=ep,best=best,history=history,seconds=time.perf_counter()-started),indent=2))
   print("TRAIN",name,ep,"loss",round(float(np.mean(losses)),4),"best_cal",round(best,6),"elapsed",round(time.perf_counter()-started,1),flush=True)
  ck=torch.load(dest,map_location="cpu",weights_only=False);qnet=Net(SPECS[spec]).cuda().eval();qnet.load_state_dict(ck["folded"]);qnet.quant=True
  cal=assess(qnet,x[1280:1440],y[1280:1440],thresholds=(-.4,-.2,0.,.2,.4));threshold=float(max(cal,key=lambda k:cal[k]["dice"]))
  # Fold the selected logit threshold into point-head bias, keeping deployed comparison >0.
  with torch.no_grad():qnet.point.bias.sub_(threshold)
  ck["folded"]=state_cpu(qnet);ck["logit_shift"]=threshold;ck["threshold_calibration"]=cal
  ck["metrics"]={tag:assess(qnet,x[a:b],y[a:b])["0.0"] for tag,a,b in [("cal",1280,1440),("audit",1440,1600),("all320",1280,1600)]}
  torch.save(ck,dest)
  result[name]=dict(widths=SPECS[spec],parameters=ck["parameters"],initial=initial[spec]["initial_cal"],metrics=ck["metrics"],epoch=ck["epoch"],kind=ck["kind"],checkpoint=str(dest),threshold_shift=threshold,history=history,seconds=time.perf_counter()-started,kd_weight=kd_weight)
  (OUT/"results.json").write_text(json.dumps(dict(reference=reference,results=result),indent=2))
  print("ARM_DONE",name,result[name]["metrics"],flush=True);del net,qnet,opt,ema,aux
 print("COMPLETE",OUT,flush=True)
if __name__=="__main__":main()
