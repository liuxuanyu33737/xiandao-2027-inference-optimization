from pathlib import Path
import re,copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
BASE=Path("outputs/slurm-1209952/hsa-bench/checked/hsa_system/submission").resolve()
STAGES=("enc1","enc2","enc3","bridge","dec3","dec2","dec1")
SPECS={"small13":(16,16,32,64),"small17":(16,32,32,64),"small16_deep":(16,16,32,80)}
class Block(nn.Module):
 def __init__(self,ci,mid,co,bn=False,dil=1):
  super().__init__();self.a=nn.Conv2d(ci,mid,3,padding=dil,dilation=dil);self.b=nn.Conv2d(mid,co,3,padding=dil,dilation=dil)
  self.n1=nn.BatchNorm2d(mid) if bn else nn.Identity();self.n2=nn.BatchNorm2d(co) if bn else nn.Identity()
 def forward(self,x,quant=False):
  def conv(c,x):
   return F.conv2d(x.half().float(),c.weight.half().float(),c.bias.float(),padding=c.padding,dilation=c.dilation) if quant else c(x)
  u=conv(self.a,x);a=F.relu(self.n1(u));v=conv(self.b,a);b=F.relu(self.n2(v))
  return b,dict(a=a,b=b,pre1=u,pre2=v)
class Attention(nn.Module):
 def __init__(self,c):
  super().__init__();self.qkv=nn.Conv2d(c,48,1,bias=False);self.proj=nn.Conv2d(16,c,1,bias=False)
 def forward(self,x):
  with torch.autocast("cuda",enabled=False):
   x=x.float();q,k,v=self.qkv(x).chunk(3,1);q=q.flatten(2).transpose(1,2);k=k.flatten(2);v=v.flatten(2)
   a=(torch.bmm(q,k)*.25).softmax(-1)
   ctx=torch.bmm(v,a.transpose(1,2)).reshape(len(x),16,16,16)
   return x+self.proj(ctx)
class Net(nn.Module):
 def __init__(self,widths=(16,32,64,128),bn=False,teacher=False):
  super().__init__();a,b,c,d=widths;self.widths=tuple(widths);self.quant=False
  ins=(1,a,b,c,d+c,c+b,b+a);outs=(a,b,c,d,c,b,a)
  self.blocks=nn.ModuleDict({name:Block(ci,112 if teacher and name=="bridge" else co,co,bn,2 if name=="bridge" else 1) for name,ci,co in zip(STAGES,ins,outs)})
  self.att=Attention(d);self.point=nn.Conv2d(a,1,1);self.spatial=nn.Conv2d(a,1,3,padding=1)
 def forward(self,x,features=False):
  f={}
  def run(name,z):
   y,d=self.blocks[name](z,self.quant)
   f.update({name+"."+k:v for k,v in d.items()});return y
  c1=run("enc1",x);p1=F.max_pool2d(c1,2);f["p1"]=p1
  c2=run("enc2",p1);p2=F.max_pool2d(c2,2);f["p2"]=p2
  c3=run("enc3",p2);p3=F.max_pool2d(c3,2);f["p3"]=p3
  c4=self.att(run("bridge",p3));f["bridge.out"]=c4
  c5=run("dec3",torch.cat((F.interpolate(c4,scale_factor=2,mode="nearest"),c3),1))
  c6=run("dec2",torch.cat((F.interpolate(c5,scale_factor=2,mode="nearest"),c2),1))
  c7=run("dec1",torch.cat((F.interpolate(c6,scale_factor=2,mode="nearest"),c1),1))
  with torch.autocast("cuda",enabled=False):z=self.point(c7.float())+self.spatial(c7.float())
  return (z,f) if features else z
def array(path,name):
 s=Path(path).read_text();m=re.search(r"\b"+name+r"\[\]\s*=\s*\{([^}]+)\}",s);assert m,name
 return np.asarray([float(v.strip().rstrip("f")) for v in m[1].split(",") if v.strip()],dtype="f4")
@torch.no_grad()
def teacher():
 net=Net(teacher=True).cuda().eval();raw=(BASE/"weights/model.bin").read_bytes();off=0
 for name in STAGES:
  for key in ("a","b"):
   conv=getattr(net.blocks[name],key);co,ci,h,w=conv.weight.shape;n=co*ci*h*w
   if h==3 and ci%16==0 and co%16==0:
    v=np.frombuffer(raw,dtype="<f2",count=n,offset=off).astype("f4").reshape(co//16,ci//16,9,4,16,4).transpose(0,4,1,3,5,2).reshape(co,ci,3,3)
   else:v=np.frombuffer(raw,dtype="<f4",count=n,offset=off).copy().reshape(co,ci,h,w)
   off+=n*4;b=np.frombuffer(raw,dtype="<f4",count=co,offset=off).copy();off+=co*4
   conv.weight.copy_(torch.from_numpy(v.copy()).cuda());conv.bias.copy_(torch.from_numpy(b).cuda())
 n=net.point.weight.numel();net.point.weight.copy_(torch.from_numpy(np.frombuffer(raw,dtype="<f4",count=n,offset=off).copy().reshape(net.point.weight.shape)).cuda());off+=n*4
 net.point.bias.copy_(torch.from_numpy(np.frombuffer(raw,dtype="<f4",count=1,offset=off).copy()).cuda());off+=4;assert off==len(raw)
 c=BASE/"csrc"
 net.att.qkv.weight.copy_(torch.from_numpy(array(c/"attention_weights.inc","qkv_w").reshape(48,128,1,1)).cuda())
 net.att.proj.weight.copy_(torch.from_numpy(array(c/"attention_weights.inc","out_w").reshape(128,16,1,1)).cuda())
 net.spatial.weight.copy_(torch.from_numpy(array(c/"readout_values.hip","local_w").reshape(1,16,3,3)).cuda())
 net.spatial.bias.copy_(torch.from_numpy(array(c/"readout_values.hip","local_b")).cuda())
 net.quant=True;net.requires_grad_(False);return net
@torch.no_grad()
def grams(net,x):
 g={}
 for b in x[:256].split(16):
  _,f=net(b,True)
  for k,z in f.items():
   if k.endswith("pre1") or k.endswith("pre2"):continue
   a=z.permute(0,2,3,1).reshape(-1,z.shape[1]).float()
   a=a[::max(1,len(a)//4096)]
   m=(a.T@a).double();g[k]=g.get(k,0)+m
 return {k:v.cpu().numpy() for k,v in g.items()}
def select(g,k):
 c=len(g)
 if k==c:return np.arange(c)
 work=g.copy();ids=[]
 for _ in range(k):
  diag=np.diag(work).copy();diag[ids]=-np.inf;i=int(np.argmax(diag));ids.append(i)
  d=work[i,i]
  if d>1e-15:work-=np.outer(work[:,i],work[i,:])/d
 return np.asarray(sorted(ids))
def project(g,ids):
 if len(ids)==len(g):return np.eye(len(g),dtype="f4")
 ridge=max(1e-8,float(np.mean(np.diag(g)))*1e-3)
 return np.linalg.solve(g[np.ix_(ids,ids)]+ridge*np.eye(len(ids)),g[:,ids].T).T.astype("f4")
def catmap(a,b):
 v=np.zeros((a.shape[0]+b.shape[0],a.shape[1]+b.shape[1]),dtype="f4");v[:a.shape[0],:a.shape[1]]=a;v[a.shape[0]:,a.shape[1]:]=b;return v
@torch.no_grad()
def initialize(t,widths,g):
 n=Net(widths).cuda().eval();mids={};outids={};maps={}
 for stage in STAGES:
  target=n.blocks[stage].b.out_channels
  mids[stage]=select(g[stage+".a"],n.blocks[stage].a.out_channels)
  outids[stage]=select(g["bridge.out" if stage=="bridge" else stage+".b"],target)
  maps[stage]=project(g[stage+".b"],outids[stage])
 inputs={"enc1":np.eye(1,dtype="f4"),"enc2":project(g["p1"],outids["enc1"]),"enc3":project(g["p2"],outids["enc2"]),"bridge":project(g["p3"],outids["enc3"]),
 "dec3":catmap(project(g["bridge.out"],outids["bridge"]),maps["enc3"]),"dec2":catmap(maps["dec3"],maps["enc2"]),"dec1":catmap(maps["dec2"],maps["enc1"])}
 for stage in STAGES:
  for key,ids,mp in [("a",mids[stage],inputs[stage]),("b",outids[stage],project(g[stage+".a"],mids[stage]))]:
   old=getattr(t.blocks[stage],key);new=getattr(n.blocks[stage],key)
   w=old.weight.detach().cpu().numpy()[ids];out=np.einsum("ockl,ci->oikl",w,mp,optimize=True)
   new.weight.copy_(torch.from_numpy(out.copy()).cuda());new.bias.copy_(old.bias[torch.as_tensor(ids,device="cuda")])
 mp=torch.from_numpy(maps["bridge"]).cuda()
 n.att.qkv.weight.copy_((t.att.qkv.weight[:,:,0,0]@mp).reshape_as(n.att.qkv.weight))
 n.att.proj.weight.copy_(t.att.proj.weight[torch.as_tensor(outids["bridge"],device="cuda")])
 n.point.load_state_dict(t.point.state_dict());n.spatial.load_state_dict(t.spatial.state_dict())
 return n
@torch.no_grad()
def add_bn(net,x):
 stats={}
 for b in x[:256].split(16):
  _,f=net(b,True)
  for name in STAGES:
   for j in (1,2):
    z=f[name+".pre"+str(j)].float();count=z.numel()//z.shape[1];s=z.sum((0,2,3)).double();ss=z.square().sum((0,2,3)).double()
    a=stats.get((name,j));stats[name,j]=(s,ss,count) if a is None else (a[0]+s,a[1]+ss,a[2]+count)
 for name in STAGES:
  for j,key in [(1,"a"),(2,"b")]:
   s,ss,count=stats[name,j];mu=(s/count).float();var=(ss/count-(s/count).square()).clamp_min(1e-5).float()
   b=nn.BatchNorm2d(len(mu)).cuda();b.running_mean.copy_(mu);b.running_var.copy_(var);b.weight.copy_((var+b.eps).sqrt());b.bias.copy_(mu)
   setattr(net.blocks[name],"n"+str(j),b)
 return net
@torch.no_grad()
def folded(net):
 n=Net(net.widths).cuda().eval()
 for name in STAGES:
  for key,bk in [("a","n1"),("b","n2")]:
   a=getattr(net.blocks[name],key);b=getattr(net.blocks[name],bk);dst=getattr(n.blocks[name],key)
   if isinstance(b,nn.BatchNorm2d):
    scale=b.weight/(b.running_var+b.eps).sqrt();dst.weight.copy_(a.weight*scale[:,None,None,None]);dst.bias.copy_((a.bias-b.running_mean)*scale+b.bias)
   else:dst.load_state_dict(a.state_dict())
 for key in ["att","point","spatial"]:getattr(n,key).load_state_dict(getattr(net,key).state_dict())
 n.quant=True;return n
@torch.no_grad()
def refresh(net,x):
 old=net.training;saved=[]
 for m in net.modules():
  if isinstance(m,nn.BatchNorm2d):
   saved.append((m,m.running_mean.clone(),m.running_var.clone(),m.num_batches_tracked.clone(),m.momentum));m.reset_running_stats();m.momentum=None
 net.train()
 for b in x[:1280].split(32):net(b)
 net.eval()
 return old,saved
@torch.no_grad()
def restore(net,state):
 old,saved=state
 for m,mu,var,c,mom in saved:m.running_mean.copy_(mu);m.running_var.copy_(var);m.num_batches_tracked.copy_(c);m.momentum=mom
 net.train(old)
@torch.no_grad()
def assess(net,x,y,thresholds=(0.,)):
 out=[]
 for b in x.split(32):out.append(net(b).float())
 z=torch.cat(out);truth=y.bool();r={}
 for t in thresholds:
  p=z>t;tp=int((p&truth).sum());fp=int((p&~truth).sum());fn=int((~p&truth).sum());r[str(t)]=dict(dice=2*tp/max(1,2*tp+fp+fn),tp=tp,fp=fp,fn=fn)
 return r
def parameter_count(net):return sum(v.numel() for v in net.parameters())
