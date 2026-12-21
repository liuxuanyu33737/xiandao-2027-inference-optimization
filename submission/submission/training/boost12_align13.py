"""Single-view student. Multiple aligned views are used during training only."""
from pathlib import Path
import math,time,random,copy,os,json
import torch
import torch.nn.functional as F
from torch import nn

def refine(api,create,d,init,data,tag,epochs=45):
 import models
 seed=19123
 torch.manual_seed(seed);rng=random.Random(seed)
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 x,y,t,q=data
 n=create(1,True)
 n.load_state_dict(torch.load(init,map_location='cpu',weights_only=True)['train_state'])
 ema=copy.deepcopy(n).eval().requires_grad_(False)
 params=list(n.parameters());opt=torch.optim.AdamW(params,weight_decay=.0001)
 sc=torch.amp.GradScaler('cuda');start=time.time();best=-1
 pack=torch.cat((x[:1280],y[:1280],t,torch.ones_like(t)),1)
 logs=[]
 for ep in range(1,epochs+1):
  pct=ep/epochs
  opt.param_groups[0]['lr']=.00027*min(ep/5,1)*(.08+.92*.5*(1+math.cos(math.pi*pct)))
  n.train()
  for ids in torch.randperm(1280,device='cuda').split(32):
   a=pack[ids]
   if rng.random()<.5:a=a.flip(-1)
   dy,dx=rng.randint(-3,3),rng.randint(-3,3)
   arr=F.pad(a,(6,6,6,6))
   def view(iy,ix):return arr[:,:,6+iy:134+iy,6+ix:134+ix]
   bx,g,u,w=view(dy,dx).split(1,1)
   sign=torch.where(torch.rand(len(ids),1,1,1,device='cuda')>.5,-1.,1.)
   sx=rng.choice([-3,-2,-1,1,2,3]);sy=rng.choice([-1,0,0,0,1])
   flip=rng.random()<.78
   if tag in ('dual','mirror','trust','cw'):sx=sy=0;flip=True
   if tag=='align' and rng.random()<.35:sx=sy=0;flip=True
   k=16
   bx2,g2,u2,w2=view(dy+sy,dx+sx)[:k].split(1,1)
   both=torch.cat((bx*sign,(bx2.flip(-1) if flip else bx2)*sign[:k]))
   with torch.autocast('cuda',dtype=torch.float16):out=n(both)
   z=out.float()[:32];z2=out.float()[32:];z2=z2.flip(-1) if flip else z2
   u=u.clamp(.00001,.99999);u2=u2.clamp(.00001,.99999)
   sup=(2*api.loss(z,g,u,w)+api.loss(z2,g2,u2,w2))/3
   z1=z[:k];z2=z2.roll((sy,sx),(-2,-1)) if sx or sy else z2
   near=w[:k]*(.02+F.max_pool2d(g[:k],5,1,2))
   if sx or sy:
    border=4
    valid=F.pad(w2[:,:,border:-border,border:-border],(border,)*4).roll((sy,sx),(-2,-1))
    near=near*valid
   p1=(z1/1.6).sigmoid();p2=(z2/1.6).sigmoid()
   consistency=((p1-p2)*(z1-z2)*near).sum()/near.sum().clamp_min(1)
   mult={'dual':4.,'mirror':.90,'align':1.75}.get(tag,1.20)
   obj=sup+mult*consistency
   if tag in ('trust','dual'):
    # Teach only the unambiguous side of current mistakes, using soft margins.
    tt=torch.logit(u.clamp(.002,.998));sgn=2*g-1
    margin=((tt.detach()-z.detach())*sgn).clamp(0,4)
    weight=(margin*(sgn*tt>0)*w*(.04+F.max_pool2d(g,5,1,2))).detach()
    err=F.smooth_l1_loss(z.clamp(-7,7),tt,reduction='none',beta=2.)
    obj=obj+.085*(err*weight).sum()/weight.sum().clamp_min(1)
   if tag=='cw':
    def spatial(q):return F.log_softmax(q.flatten(2)/2.,dim=-1)
    lp=spatial(torch.logit(u).masked_fill(w==0,-100));lq=spatial(z.masked_fill(w==0,-100))
    obj=obj+.24*((lp-lq)*lp.exp()).sum()/len(z)
   opt.zero_grad(set_to_none=True);sc.scale(obj).backward();sc.unscale_(opt)
   nn.utils.clip_grad_norm_(params,5.);sc.step(opt);sc.update()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(n.parameters()),.016)
  if ep%5 and ep!=epochs:continue
  with torch.no_grad():
   models.refresh(ema,x[:1280]);model=api.fold(ema,1);pr=torch.cat([model(b) for b in x[1280:1440].split(32)]).sigmoid()
   cal=api.score(pr,y[1280:1440]);assert torch.isfinite(pr).all()
   if best<cal[0]:
    best=cal[0];torch.save(dict(folded=api.state(model),train_state=api.state(ema),epoch=ep,name=tag,channels=1,mode='long',height=15,parameters=sum(j.numel() for j in model.parameters()),cal=cal,seed=seed),d/(tag+'.pt'))
   logs.append([ep,cal]);print(tag,ep,cal,'best',best,round(time.time()-start,2),flush=True)
 with torch.no_grad():
  ck=torch.load(d/(tag+'.pt'),map_location='cpu',weights_only=True);model.load_state_dict(ck['folded'])
  pred=torch.cat([model(a) for a in x[1280:].split(32)]).sigmoid()
  score=api.score(pred,y[1280:]);b=pred[160:]>ck['cal'][1];g=y[1440:]>.5
  audit=2*int((b&g).sum())/int(b.sum()+g.sum())
  res=dict(tag=tag,epoch=ck['epoch'],cal=ck['cal'],score=score,audit=audit,logs=logs)
  (d/(tag+'.json')).write_text(json.dumps(res))
  print('CHECK320',tag,score,audit,ck['epoch'],flush=True)
 return res
