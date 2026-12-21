from pathlib import Path
import re,copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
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
