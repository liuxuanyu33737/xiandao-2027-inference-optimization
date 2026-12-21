"""Train an optional global attention block on the deployed U-Net bottleneck."""
import json,os,sys
from pathlib import Path
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"maxup_20261121"))
import train as base

class Attention(nn.Module):
    def __init__(self,scale):
        super().__init__()
        self.scale=scale
        self.qkv=nn.Conv2d(128,48,1,bias=False)
        self.project=nn.Conv2d(16,128,1,bias=False)
        nn.init.zeros_(self.project.weight)
    def forward(self,x):
        q,k,v=[t.flatten(2).transpose(1,2).contiguous() for t in self.qkv(x*self.scale).chunk(3,1)]
        att=torch.bmm(q.float(),k.float().transpose(1,2)).mul(.25).softmax(-1)
        ctx=torch.bmm(att,v.float()).transpose(1,2).reshape(len(x),16,16,16)
        return x+self.project(ctx)

def attach(net,adapter):
    return net.bridge.register_forward_hook(lambda module,inputs,out:adapter(out))

def main():
    root=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"fit"
    root.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    x,y=base.data()
    net=base.model().eval().requires_grad_(False)
    features=[]
    hook=net.bridge.register_forward_hook(lambda m,i,o:features.append(o.detach()))
    with torch.no_grad():net(x[:32])
    hook.remove()
    scale=1/max(.1,float(features.pop().square().mean().sqrt()))
    rows={}
    for seed in (8243,19337):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        rng=torch.Generator(device="cuda").manual_seed(seed+7)
        adapter=Attention(scale).cuda()
        hook=attach(net,adapter)
        optimizer=torch.optim.AdamW(adapter.parameters(),lr=.001,weight_decay=.001)
        epochs=24
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00006)
        best=-1.
        curve=[]
        for epoch in range(1,epochs+1):
            for ids in torch.randperm(1280,device="cuda",generator=rng).split(32):
                image,label=base.view(x[ids],y[ids],rng)
                optimizer.zero_grad(set_to_none=True)
                objective=base.recipe.loss(net(image),label)
                objective.backward()
                optimizer.step()
            scheduler.step()
            if epoch not in (2,4,8,16,24):continue
            q=base.recipe.evaluate(net,x[1280:1440],y[1280:1440],thresholds=(.5,))["0.50"]["dice"]
            curve.append(dict(epoch=epoch,dice=q))
            if q>best:
                best=q
                torch.save(dict(weights={k:v.detach().cpu().clone() for k,v in adapter.state_dict().items()},scale=scale,seed=seed,epoch=epoch,cal=q),root/f"{seed}.pt")
            print(seed,epoch,q,best,flush=True)
        hook.remove()
        rows[seed]=curve
    chosen=max(rows,key=lambda seed:max(it["dice"] for it in rows[seed]))
    (root/"fit.json").write_text(json.dumps(dict(rows=rows,selected=chosen,scale=scale),indent=2))
    print("DONE",chosen,flush=True)
if __name__=="__main__":main()
