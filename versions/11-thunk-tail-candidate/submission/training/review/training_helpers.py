import math
import numpy as np
import torch
import torch.nn.functional as F
class AdaBound(torch.optim.Optimizer):
 def __init__(self,params,lr=1e-4):
  super().__init__(params,dict(lr=lr,base_lr=lr))
 @torch.no_grad()
 def step(self,closure=None):
  for group in self.param_groups:
   for p in group["params"]:
    if p.grad is None:continue
    g=p.grad.add(p,alpha=1e-4);s=self.state[p]
    if not s:s.update(t=0,m=torch.zeros_like(p),v=torch.zeros_like(p))
    s["t"]+=1;t=s["t"];s["m"].mul_(.9).add_(g,alpha=.1);s["v"].mul_(.999).addcmul_(g,g,value=.001)
    final=.01*group["lr"]/group["base_lr"]
    rate=group["lr"]*math.sqrt(1-.999**t)/(1-.9**t)
    rate=(rate/(s["v"].sqrt()+1e-8)).clamp_(final*(1-1/(.001*t+1)),final*(1+1/(.001*t)))
    p.addcmul_(s["m"],rate,value=-1)
def patching(bx,by,rng,gen):
 n=len(bx);h=int(np.clip(round(128*rng.beta(.3,.3)),16,112));w=int(np.clip(round(128*rng.beta(.3,.3)),16,112))
 xx=torch.empty_like(bx);yy=torch.empty_like(by)
 for top,left,hh,ww in ((0,0,h,w),(0,w,h,128-w),(h,0,128-h,w),(h,w,128-h,128-w)):
  perm=torch.randperm(n,device="cuda",generator=gen);sy=int(rng.integers(0,129-hh));sx=int(rng.integers(0,129-ww))
  xx[:,:,top:top+hh,left:left+ww]=bx[perm,:,sy:sy+hh,sx:sx+ww]
  yy[:,:,top:top+hh,left:left+ww]=by[perm,:,sy:sy+hh,sx:sx+ww]
 return xx,yy
