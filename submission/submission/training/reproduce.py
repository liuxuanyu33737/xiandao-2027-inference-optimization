from pathlib import Path
import sys,os,shutil,hashlib,subprocess,time,math,json,random,copy,zipfile,re
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import models
from models import STAGES
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()/'boost12_reproduction'
def data():
 a=np.load("data/data.npy",mmap_mode="r")[:1600].astype("f8");a-=a.mean((1,2),keepdims=True);s=a.std((1,2),keepdims=True);np.divide(a,s,out=a,where=s!=0)
 x=torch.from_numpy(a.astype("f4")[:,None]).cuda()
 y=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[:1600].astype("f4")[:,None]).cuda()
 assert x.shape==y.shape==(1600,1,128,128)
 return x,y
def score(a,b):
 a=a.detach().float().cpu().numpy().ravel(); b=b.cpu().numpy().ravel()>.5
 q=np.clip(np.ceil(a*1000).astype('i4'),0,1000)
 c=np.bincount(q,minlength=1001)[::-1].cumsum()[::-1][1:];t=np.bincount(q[b],minlength=1001)[::-1].cumsum()[::-1][1:]
 s=2*t/(b.sum()+c);k=int(s.argmax())
 return [float(s[k]),k/1000,float(s[500])]
def state(n):return {k:v.detach().cpu().clone() for k,v in n.state_dict().items()}
def dice(p,g,w):
 return 1-(2*(w*p*g).sum()+1)/((w*(p+g)).sum()+1)
class Axis(nn.Module):
 def __init__(self,w):
  super().__init__();self.r=nn.Parameter(torch.zeros_like(w[:,:,:1,:]));self.c=nn.Parameter(torch.zeros_like(w[:,:,:,:1]))
 def forward(self,w):
  return w+.35*(F.pad(self.r,(0,0,1,1))+F.pad(self.c,(1,1,0,0)))
def combined(z,g,w):
 p=z.sigmoid();b=F.binary_cross_entropy_with_logits(z,g,reduction='none')
 axes=(1,2,3);pd=1-(2*(w*p*g).sum(axes)+1)/((w*(p+g)).sum(axes)+1)
 return .5*((1+(p-g).square())*b*w).sum()/w.sum()+.75*(dice(p,g,w)+pd.mean())
def phase_channels(a):
 # Adjacent trace phase difference in the vertical analytic signal.
 f=torch.fft.fft(a.float(),dim=-2)
 h=torch.zeros(128,device=a.device);h[0]=1;h[1:64]=2;h[64]=1
 q=torch.fft.ifft(f*h[None,None,:,None],dim=-2)
 l=q[:,:,:,:-2];r=q[:,:,:,2:]
 d=r*l.conj()/(l.abs()*r.abs()+.001)
 features=torch.cat((d.imag,d.real-1),1)
 return F.pad(features,(1,1,0,0))

hard=combined
def literal(v):return ",".join(format(float(x),".9e")+"f" for x in v.reshape(-1))
def pack(ck):
 st=ck["folded"];chunks=[];ci=[];co=[]
 for name in STAGES:
  for part in ["a","b"]:
   w=st["blocks."+name+"."+part+".weight"].numpy().astype("<f4");b=st["blocks."+name+"."+part+".bias"].numpy().astype("<f4")
   o,i,k,_=w.shape;ci.append(i);co.append(o)
   if o%16==0 and i%16==0:
    buf=w.reshape(o//16,16,i//16,4,4,9).transpose(0,2,5,3,1,4).astype("<f2").tobytes();chunks.extend([buf,bytes(w.nbytes-len(buf))])
   else:chunks.append(w.tobytes())
   chunks.append(b.tobytes())
 w=st["point.weight"].numpy().astype("<f4");b=st["point.bias"].numpy().astype("<f4");ci.append(w.shape[1]);co.append(1);chunks.extend([w.tobytes(),b.tobytes()])
 return b"".join(chunks),ci,co
def putweights(p,ck):
 blob,ci,co=pack(ck);assert len(blob)==656772
 (p/'weights/model.bin').write_bytes(blob)
 st=ck['folded'];lit=literal;w=lambda k:st[k].numpy()
 c=p/'csrc'
 for a in (c,c/'reference_gpu'):
  (a/'attention_weights.inc').write_text('__device__ __constant__ float qkv_w[]={'+lit(w('att.qkv.weight'))+'};\n__device__ __constant__ float out_w[]={'+lit(w('att.proj.weight'))+'};\n')
  (a/'readout_values.hip').write_text('__device__ __constant__ float local_w[]={'+lit(w('spatial.weight'))+'};\n__device__ __constant__ float local_b[]={'+lit(w('spatial.bias'))+'};\n')
 f=c/'head_project.hip';s=f.read_text()
 mat=np.zeros((16,16),np.float32);mat[:9]=w('spatial.weight').reshape(16,9).T;mat[9]=w('point.weight').ravel()
 for key,vals in [('wf',mat),('wh',mat.astype('f2'))]:
  s,num=re.subn(key+r'\[256\]=\{[^}]+\}',key+'[256]={'+lit(vals)+'}',s);assert num==1
 s,num=re.subn(r'float hb=[^;]+;', 'float hb='+lit(w('point.bias'))+',lb='+lit(w('spatial.bias'))+';',s);assert num==1;f.write_text(s)
def metrics(m,y):
 tp=int((m&y).sum());a=int(m.sum());b=int(y.sum())
 return dict(tp=tp,fp=a-tp,fn=b-tp,dice=2*tp/(a+b))
def optimum(z,y):
 a=z.reshape(-1);ix=np.argsort(a);vals=a[ix];pos=y.reshape(-1)[ix].cumsum();tot=pos[-1]
 q=2*(tot-pos)/(tot+len(ix)-1-np.arange(len(ix)))
 q[:-1][vals[1:]==vals[:-1]]=0
 k=q.argmax();v=float(vals[k]);return dict(probability=1/(1+math.exp(-v)),logit=v,**metrics(z>np.float32(v),y))

def teach(private):
 src=ROOT/'source';src.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(private/'mentor12_clean.zip') as z:
  assert set(z.namelist()) and all(Path(s).name==s for s in z.namelist())
  z.extractall(src)
 assert (src/'split.json').read_bytes()==(HERE/'split.json').read_bytes()
 sys.path.insert(0,str(src))
 from teacher_api import ProbabilityTeacher
 net=ProbabilityTeacher(HERE/'teacher_recipe.json',private)
 ids=json.loads((src/'split.json').read_text())['train']
 raw=np.load('data/data.npy',mmap_mode='r')
 y=np.concatenate([net.predict_raw(raw[ids[i:i+32]]).astype('f4') for i in range(0,len(ids),32)])
 torch.save(torch.from_numpy(y)[:,None],ROOT/'soft.pt')
def analytic(x):
 f=torch.fft.fft(x.float(),dim=-2)
 h=torch.zeros(128,device=x.device);h[0]=1;h[1:64]=2;h[64]=1
 return torch.fft.ifft(f*h[None,None,:,None],dim=-2).imag
def feat(x,q):
 a,b=F.pad(x,(1,1,0,0),'replicate'),F.pad(q,(1,1,0,0),'replicate')
 l,r,u,v=a[:,:,:,:-2],a[:,:,:,2:],b[:,:,:,:-2],b[:,:,:,2:]
 denom=torch.sqrt((l*l+u*u)*(r*r+v*v))
 return torch.cat((x,q,(l*v-u*r)/(denom+.001),(l*r+u*v-denom)/(denom+.001)),1)
def inputs():
 s=json.loads((ROOT/'source/split.json').read_text());ids=s['train']+s['val']
 assert sorted(ids)==list(range(1600)) and len(s['train'])==1280
 x,y=data();x=x[ids];y=y[ids]
 t=torch.load(ROOT/'soft.pt',weights_only=True).cuda().clamp(1e-5,1-1e-5)
 assert t.shape==x[:1280].shape
 q=analytic(x)
 return x,y,t,q
def aug(ids,pack,rng):
 x,q,y,t=pack[ids].split(1,dim=1)
 if rng.random()<.5:x,q,y,t=[b.flip(-1) for b in (x,q,y,t)]
 sign=torch.where(torch.rand((len(ids),1,1,1),device='cuda')>.5,-1.,1.)
 x=x*sign;q=q*sign
 dx,dy=rng.randint(-4,4),rng.randint(-4,4)
 pair=F.pad(torch.cat((x,q,y,t),1),(4,4,4,4),'reflect')[:,:,4+dy:132+dy,4+dx:132+dx]
 mask=torch.ones_like(y)
 if dx>0:mask[:,:,:,-dx:]=0
 if dx<0:mask[:,:,:,:-dx]=0
 if dy>0:mask[:,:,-dy:]=0
 if dy<0:mask[:,:,:-dy]=0
 return (*pair.split(1,1),mask)
def loss(z,y,t,w):
 z=z.float()
 near=(1+3*F.max_pool2d(y,5,1,2))*w
 b=F.binary_cross_entropy_with_logits(z/1.6,(torch.logit(t)/1.6).sigmoid(),reduction='none')
 return combined(z,y,w)+1.6*(2.56*(near*b).sum()/near.sum()+.55*dice(z.sigmoid(),t,w))
def aide():
 import models
 n=models.Net((32,64,96,160),bn=True)
 n.blocks['enc1'].a=nn.Conv2d(4,32,3,padding=1)
 return n.cuda()

def student(ch,bn):
 import models
 n=models.Net((16,32,32,64),bn=bn)
 if ch!=1:n.blocks['enc1'].a=nn.Conv2d(ch,16,3,padding=1)
 if bn:
  for m in list(n.blocks.modules()):
   if isinstance(m,nn.Conv2d):nn.utils.parametrize.register_parametrization(m,'weight',Axis(m.weight))
 return n.cuda()
@torch.no_grad()
def fold(net,ch):
 n=student(ch,False).eval()
 for k,v in net.blocks.items():
  for name,bk in [('a','n1'),('b','n2')]:
   conv,bn=getattr(v,name),getattr(v,bk)
   b=getattr(n.blocks[k],name);scale=bn.weight/(bn.running_var+bn.eps).sqrt()
   b.weight.copy_(conv.weight*scale[:,None,None,None]);b.bias.copy_((conv.bias-bn.running_mean)*scale+bn.bias)
 for k in ('att','point','spatial'):getattr(n,k).load_state_dict(getattr(net,k).state_dict())
 n.quant=True;return n
def relational(z,y,t,w):
 # Rank a centerline pixel above adjacent competing background.
 s=0
 for axis in (2,3):
  delta=z-z.roll(1,axis);g=y-y.roll(1,axis);v=t-t.roll(1,axis)
  active=w*w.roll(1,axis)*g.abs()*(.3+.7*v.abs())
  if axis==2:active[:,:,0,:]=0
  else:active[:,:,:,0]=0
  s=s+(F.softplus(.55-g*delta)*active).sum()/active.sum().clamp_min(1.)
 return s*.5
def features(u):
 return F.normalize(u.float(),dim=1,eps=1e-5)
def fit2(d,tag,ch,epochs,seed,init=None,use_guide=True,rotation=0.,rank=.075):
 import models
 torch.manual_seed(seed);rng=random.Random(seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 x,y,t,q=inputs();pack=torch.cat((x[:1280],q[:1280],y[:1280],t),1)
 valid=feat(x,q) if ch==4 else x
 guide=aide().eval().requires_grad_(False)
 assert not use_guide
 n=student(ch,True)
 if init:n.load_state_dict(torch.load(init,map_location='cpu',weights_only=True)['train_state'])
 ema=copy.deepcopy(n).requires_grad_(False).eval()
 aux=nn.ModuleList([nn.Conv2d(32,1,1),nn.Conv2d(32,1,1)]).cuda()
 project=nn.ModuleList([nn.Conv2d(32,96,1,bias=False),nn.Conv2d(32,64,1,bias=False),nn.Conv2d(16,32,1,bias=False)]).cuda()
 phase=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,2,1)).cuda()
 pars=list(n.parameters())+list(aux.parameters())+list(project.parameters())+list(phase.parameters())
 opt=torch.optim.AdamW(pars,lr=.001,weight_decay=.0001);sc=torch.amp.GradScaler('cuda')
 best=-1;now=time.time();logs=[];target=d/(tag+'.pt')
 for ep in range(1,epochs+1):
  pct=ep/epochs;lr=(.00027 if init else .00185)*min(1,ep/5)*(.035+.965*.5*(1+math.cos(math.pi*pct)))
  for g in opt.param_groups:g['lr']=lr
  n.train()
  for ids in torch.randperm(1280,device='cuda').split(32):
   a,b,c,e,w=aug(ids,pack,rng)
   if rotation:
    ang=(torch.rand((len(ids),1,1,1),device='cuda')-.5)*2*rotation*min(1,(1-pct)*3)
    a,b=a*ang.cos()+b*ang.sin(),b*ang.cos()-a*ang.sin()
   u=feat(a,b)
   keys=('dec3.b','dec2.b','dec1.b')
   with torch.autocast('cuda',dtype=torch.float16):
    if use_guide:
     with torch.no_grad():gz,gf=guide(u,True)
    z,f=n(u if ch==4 else a,True)
    pred=[m(f[k]) for m,k in zip(aux,keys)]
    pt=phase(f['dec1.b'])
    if use_guide:maps=[m(f[k]) for m,k in zip(project,keys)]
   z=z.float()
   mixed=e
   if use_guide:
    mixed=.78*e+.22*gz.float().sigmoid()
   obj=loss(z,c,mixed,w)
   for o in pred:obj=obj+.08*combined(o.float(),F.adaptive_max_pool2d(c,o.shape[-2:]),F.adaptive_avg_pool2d(w,o.shape[-2:]))
   if use_guide:
    for o,k in zip(maps,keys):
     fm=F.adaptive_avg_pool2d(w*(1+3*F.max_pool2d(c,5,1,2)),o.shape[-2:])
     obj=obj+.09*(1-.8*pct)*((1-(features(o)*features(gf[k])).sum(1,keepdim=True))*fm).mean()
   obj=obj+(.18 if ch==1 else .05)*max(.12,1-pct)*(F.smooth_l1_loss(pt.float(),u[:,2:],reduction='none',beta=.25)*w).mean()
   if rank:obj=obj+rank*min(1,ep/15)*relational(z,c,e,w)
   opt.zero_grad(set_to_none=True);sc.scale(obj).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(pars,5.);sc.step(opt);sc.update()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(n.parameters()),.02 if ep>4 else .1)
  if ep%10 and ep not in (1,5,epochs):continue
  with torch.no_grad():
   models.refresh(ema,valid);ema.eval();model=fold(ema,ch)
   z=torch.cat([model(a) for a in valid[1280:1440].split(32)])
   cal=score(z.sigmoid(),y[1280:1440]);assert torch.isfinite(z).all()
   if cal[0]>best:
    best=cal[0]
    torch.save(dict(folded=state(model),train_state=state(ema),epoch=ep,name=tag,channels=ch,parameters=sum(u.numel() for u in model.parameters()),cal=cal,seed=seed),target)
   logs.append([ep,cal,round(time.time()-now,2)])
   (d/(tag+'.json')).write_text(json.dumps(logs))
   print(tag,ep,cal,'best',best,logs[-1][-1],flush=True)
 with torch.no_grad():
  model.load_state_dict(torch.load(target,map_location='cpu',weights_only=True)['folded'])
  z=torch.cat([model(a) for a in valid[1280:].split(32)])
  print('CHECK320',tag,score(z.sigmoid(),y[1280:]),flush=True)
 return target

class Cross(nn.Module):
 def __init__(self,w):
  super().__init__();self.r=nn.Parameter(torch.zeros_like(w[:,:,:1,:]));self.c=nn.Parameter(torch.zeros_like(w[:,:,:,:1]));self.dy=w.shape[-2]//2
 def forward(self,w):return w+.35*(F.pad(self.r,(0,0,self.dy,self.dy))+F.pad(self.c,(1,1,0,0)))
def stretch(k):
 def create(ch,bn):
  import models
  n=models.Net((16,32,32,64),bn=bn)
  n.blocks['enc1'].a=nn.Conv2d(1,16,(k,3),padding=(k//2,1))
  if bn:
   for m in list(n.blocks.modules()):
    if isinstance(m,nn.Conv2d):nn.utils.parametrize.register_parametrization(m,'weight',Cross(m.weight))
  return n.cuda()
 return create
def label(p,k):
 ck=torch.load(p,map_location='cpu',weights_only=True);ck['mode']='long';ck['height']=k;torch.save(ck,p)
def run():
 d=ROOT
 k=15;global student
 student=stretch(k)
 ck=torch.load(HERE/"phase_init.pt",map_location='cpu',weights_only=True)
 for key,w in list(ck['train_state'].items()):
  if key.startswith('blocks.enc1.a.') and w.ndim==4 and w.shape[-2]==3:
   ck['train_state'][key]=F.pad(w,(0,0,6,6))
 init=d/'start.pt';torch.save(ck,init)
 dest=fit2(d,'extend',1,70,13201,init,use_guide=False,rank=0.)
 label(dest,k)
 finetune(d,Path(sys.argv[2]).resolve())
 train(d,'mirror')

 import boost12_offset13 as off
 api=sys.modules[__name__];warm=d/'mirror.pt'
 cfg=inputs()
 info=off.targets(api,d,Path(sys.argv[2]).resolve(),cfg[0]) if 0.0 else None
 off.fit(api,student,d,warm,cfg,info,40,0.0)
 from boost12_align13 import refine
 init=d/'offset13.pt'
 refine(api,student,d,init,cfg,'cw',25)


@torch.no_grad()
def hints_for(d,x,H):
 src=ROOT/'source'
 sys.path.insert(0,str(src))
 from teacher_api import ProbabilityTeacher
 r=json.loads((src/'recipe.json').read_text());r['model_order']=['far']
 (d/'one.json').write_text(json.dumps(r))
 n=ProbabilityTeacher(d/'one.json',H).models[0];b=n.backbone;cache={}
 hooks=[]
 for key in ('correspondence','dec1','head','context_head'):
  def hook(mod,inp,out,k=key):
   j=out.float()
   if j.shape[1]==1:cache[k]=j
   else:cache[k]=torch.log1p(j.square().mean(1,keepdim=True))
  hooks.append(getattr(b,key).register_forward_hook(hook))
 def norm(t):
  return ((t-t.mean((2,3),True))/t.std((2,3),keepdim=True).clamp_min(1e-4)).clamp(-4,4)
 all_=[]
 for i,a in enumerate(x[:1280].split(16)):
  v=0
  for sign,flip in [(1,False),(-1,False),(1,True),(-1,True)]:
   z,aux=n((a.flip(-1) if flip else a)*sign,return_aux=True)
   f=[norm(cache[k]) for k in ('correspondence','dec1','head','context_head')]+[norm(F.interpolate(h,size=(128,128),mode='bilinear',align_corners=False)) for h in aux]
   f=torch.cat(f,1)
   v=v+(f.flip(-1) if flip else f)*.25
  all_.append(v.half())
  if i%20==0:print('TEACH',i,flush=True)
 for h in hooks:h.remove()
 y=torch.cat(all_,dim=0);assert torch.isfinite(y).all()
 torch.use_deterministic_algorithms(False);return y
def finetune(d,H):
 import models
 seed=13401;torch.manual_seed(seed);rng=random.Random(seed)
 x,y,t,q=inputs()
 hints=hints_for(d,x,H)
 torch.manual_seed(seed)
 global student
 student=stretch(15)
 n=student(1,True);ck=torch.load(d/'extend.pt',map_location='cpu',weights_only=True)
 n.load_state_dict(ck['train_state'])
 ema=copy.deepcopy(n).eval().requires_grad_(False)
 heads=nn.ModuleList([nn.Sequential(nn.Conv2d(a,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,k,1)) for a,k in [(16,1),(16,3),(32,1),(32,1)]]).cuda()
 pars=list(n.parameters())+list(heads.parameters());opt=torch.optim.AdamW([dict(params=n.parameters()),dict(params=heads.parameters())],weight_decay=.0001)
 sc=torch.amp.GradScaler('cuda');best=-1;now=time.time()
 for ep in range(1,71):
  rate=.5+.5*math.cos(math.pi*ep/70)
  opt.param_groups[0]['lr']=.00022*max(.07,rate)*min(1,ep/10)
  opt.param_groups[1]['lr']=.002*max(.1,rate)
  n.train()
  for ids in torch.randperm(1280,device='cuda').split(32):
   batch=torch.cat((x[ids],y[ids],t[ids],torch.ones_like(t[ids]),hints[ids].float()),1)
   if rng.random()<.5:batch=batch.flip(-1)
   dx,dy=rng.randint(-3,3),rng.randint(-3,3)
   batch=F.pad(batch,(3,3,3,3))[:,:,3+dy:131+dy,3+dx:131+dx]
   a,c,u,w,targets=torch.split(batch,[1,1,1,1,6],dim=1)
   a=a*torch.where(torch.rand((len(ids),1,1,1),device='cuda')>.5,-1.,1.)
   with torch.autocast('cuda',dtype=torch.float16):
    z,f=n(a,True)
    probes=[m(f[k]) for m,k in zip(heads,('enc1.b','dec1.b','dec3.b','dec2.b'))]
   obj=loss(z,c,u.clamp(1e-5,1-1e-5),w)
   near=w*(1+3*F.max_pool2d(c,5,1,2))
   for pred,tar in zip(probes,torch.split(targets,[1,3,1,1],dim=1)):
    shp=pred.shape[-2:];err=F.smooth_l1_loss(pred.float(),F.adaptive_avg_pool2d(tar,shp),reduction='none',beta=.4)
    obj=obj+.18*(.4+.6*rate)*(err*F.adaptive_avg_pool2d(near,shp)).mean()
   opt.zero_grad(set_to_none=True);sc.scale(obj).backward();sc.unscale_(opt);nn.utils.clip_grad_norm_(pars,5.);sc.step(opt);sc.update()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(n.parameters()),.012)
  if ep%5:continue
  with torch.no_grad():
   models.refresh(ema,x);model=fold(ema,1);z=torch.cat([model(b) for b in x[1280:1440].split(32)])
   cal=score(z.sigmoid(),y[1280:1440])
   if best<cal[0]:
    best=cal[0];torch.save(dict(folded=state(model),train_state=state(ema),epoch=ep,name='hidden',channels=1,mode='long',height=15,parameters=sum(u.numel() for u in model.parameters()),cal=cal,seed=seed),d/'hidden.pt')
   print('HIDDEN',ep,cal,'best',best,round(time.time()-now,1),flush=True)


def base():
 global student
 student=stretch(15);net=student(1,True)
 net.load_state_dict(torch.load(ROOT/'hidden.pt',map_location='cpu',weights_only=True)['train_state'])
 return net.eval()

def weighted(a,w):
 return (a*w).sum()/w.sum().clamp_min(1)
def local(z,g,t,w):
 # Compare adjacent scores along the column axis. Teacher and label must agree on order.
 v=torch.logit(t.clamp(.002,.998));dv=v.diff(dim=-1);dg=g.diff(dim=-1)
 weight=(dg*dv>0).float()*w[...,1:]*w[...,:-1]
 target=(dv*.55).sigmoid()
 return weighted(F.binary_cross_entropy_with_logits(z.diff(dim=-1)*.55,target,reduction='none'),weight)
def train(d,tag,seed=15119,epochs=50):
 import models
 torch.manual_seed(seed);rng=random.Random(seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 x,y,t,q=inputs()
 n=base();ema=copy.deepcopy(n).eval().requires_grad_(False)
 params=list(n.parameters())
 opt=torch.optim.AdamW(params,weight_decay=.0001);sc=torch.amp.GradScaler('cuda')
 start=time.time();best=-1
 pack=torch.cat((x[:1280],y[:1280],t,torch.ones_like(t)),1)
 for ep in range(1,epochs+1):
  pct=ep/epochs
  opt.param_groups[0]['lr']=.00032*min(ep/5,1)*(.08+.92*.5*(1+math.cos(math.pi*pct)))
  n.train()
  for ids in torch.randperm(1280,device='cuda').split(32):
   a=pack[ids]
   if tag!='canon' and rng.random()<.5:a=a.flip(-1)
   dy,dx=rng.randint(-3,3),rng.randint(-3,3)
   a=F.pad(a,(3,3,3,3))[:,:,3+dy:131+dy,3+dx:131+dx]
   bx,g,u,w=a.split(1,1);u=u.clamp(.00001,.99999)
   bx=bx*torch.where(torch.rand(len(ids),1,1,1,device='cuda')>.5,-1.,1.)
   if tag=='mirror':
    # One branch is reversed. Both see the same crop, polarities and labels.
    bx=torch.cat((bx,bx[:16].flip(-1)),0)
   with torch.autocast('cuda',dtype=torch.float16):out=n(bx)
   z=out.float()[:32];obj=loss(z,g,u,w)
   if tag=='mirror':
    z2=out.float()[32:].flip(-1)
    obj=.667*obj+.333*loss(z2,g[:16],u[:16],w[:16])
    near=w[:16]*(.02+F.max_pool2d(g[:16],5,1,2))
    p1=(z[:16]/1.6).sigmoid();p2=(z2/1.6).sigmoid()
    obj=obj+min(ep/10,1)*.90*weighted((p1-p2)*(z[:16]-z2),near)
   if tag in ('local','canon'):
    obj=obj+.30*local(z,g,u,w)
   opt.zero_grad(set_to_none=True);sc.scale(obj).backward();sc.unscale_(opt)
   nn.utils.clip_grad_norm_(params,5.);sc.step(opt);sc.update()
   with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(n.parameters()),.016)
  if ep%5 and ep!=epochs:continue
  with torch.no_grad():
   models.refresh(ema,x);model=fold(ema,1);pr=torch.cat([model(b) for b in x[1280:1440].split(32)]).sigmoid()
   cal=score(pr,y[1280:1440])
   if best<cal[0]:
    best=cal[0];torch.save(dict(folded=state(model),train_state=state(ema),epoch=ep,name=tag,channels=1,mode='long',height=15,parameters=sum(j.numel() for j in model.parameters()),cal=cal,seed=seed),d/(tag+'.pt'))
   print(tag,ep,cal,'best',best,round(time.time()-start,2),flush=True)
 with torch.no_grad():
  model.load_state_dict(torch.load(d/(tag+'.pt'),map_location='cpu',weights_only=True)['folded'])
  print('CHECK320',tag,score(torch.cat([model(a) for a in x[1280:].split(32)]).sigmoid(),y[1280:]),flush=True)

def export(target,checkpoint):
 assert not target.exists()
 shutil.copytree(HERE.parent,target)
 ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
 key='blocks.enc1.a.weight';w=ck['folded'][key]
 assert tuple(w.shape)==(16,1,15,3)
 state=dict(ck['folded']);state[key]=w[:,:,6:9,:].contiguous()
 putweights(target,{'folded':state})
 ww=np.pad(w.numpy()[:,0],((0,0),(0,1),(0,0))).reshape(16,8,2,3).transpose(0,1,3,2)
 vals=','.join(format(float(v),'.10e')+'f' for v in ww.astype('f2').ravel())
 for folder in (target/'csrc',target/'csrc/reference_gpu'):
  file=folder/'fast_edges.hip';content,count=re.subn(r'first_weights\[16\*48\]=\{[^}]+\}', 'first_weights[16*48]={'+vals+'}',file.read_text());assert count==1;file.write_text(content)
 for name in ['gpu_transfer','model_features','head_project','thunk','reference_gpu','reference']:
  subprocess.run(['bash',str(target/'csrc'/('build_'+name+'.sh'))],check=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='teach':teach(Path(sys.argv[2]).resolve())
 elif mode=='train':run()
 elif mode=='export':export(Path(sys.argv[2]).resolve(),Path(sys.argv[3]) if len(sys.argv)>3 else HERE/'student.pt')
 else:raise ValueError(mode)
