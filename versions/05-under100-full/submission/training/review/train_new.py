"""Fine-tune article methods absent from the previous screen with an existing common recipe."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve()==ROOT and os.environ.get("SLURM_JOB_ID")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from training_helpers import AdaBound,patching
source=(ROOT/"experiments/tricks_20261121/run.py").read_text()
source=source.replace("    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)",'''    model.load_state_dict(INITIAL['unfolded'])
    dropout_flag={"on":False}
    dropout_hook=model.bridge.register_forward_hook(lambda m,a,out:F.dropout2d(out,.1,dropout_flag["on"])) if spec["name"]=="dropout" else None
    rate=.0002 if spec["name"]=="batch64_scaled_lr" else .0001
    optimizer = AdaBound(model.parameters(),lr=rate) if spec["name"]=="adabound" else torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=1e-4)''')
source=source.replace("eta_min=.00005","eta_min=rate*.1")
source=source.replace("    best, record, history, curve = -1., None, [], []","    best, record, history, curve = -1., None, [], []\n    policy_rng=np.random.default_rng(seed+17)\n    batch_size=64 if spec['name']=='batch64_scaled_lr' else32".replace("else32","else 32"))
source=source.replace("        model.train()\n        order","        model.train()\n        dropout_flag['on']=spec['name']=='dropout'\n        order")
source=source.replace("range(0, 1280, 32):\n            idx = order[i:i + 32]","range(0, 1280, batch_size):\n            idx = order[i:i + batch_size]")
source=source.replace("            bx, by = x[idx], y[idx]","            bx, by = x[idx], y[idx]\n            bt=TEACHER[idx] if spec['name']=='distillation' else None")
source=source.replace("                bx, by = bx.flip(-1), by.flip(-1)","                bx, by = bx.flip(-1), by.flip(-1)\n                if bt is not None:bt=bt.flip(-1)")
source=source.replace("if torch.rand(1, generator=aug_rng, device='cuda').item() < .5:\n                bx, by = bx.flip(-2), by.flip(-2)","if torch.rand(1, generator=aug_rng, device='cuda').item() < .5 and spec['name']!='hflip_only':\n                bx, by = bx.flip(-2), by.flip(-2)\n                if bt is not None:bt=bt.flip(-2)")
source=source.replace("                by = F.grid_sample(by, grid, mode='nearest', align_corners=False)","                by = F.grid_sample(by, grid, mode='nearest', align_corners=False)\n                if bt is not None:bt=F.grid_sample(bt,grid,align_corners=False)")
source=source.replace("            if spec['smoothing']:",'''            if spec['name']=='ricap' and policy_rng.random()<.5:
                bx,by=patching(bx,by,policy_rng,aug_rng)
            if spec['name']=='random_erasing' and policy_rng.random()<.25:
                h,w=map(int,policy_rng.integers(8,25,size=2));top=int(policy_rng.integers(0,129-h));left=int(policy_rng.integers(0,129-w))
                bx[:,:,top:top+h,left:left+w]=torch.randn((len(bx),1,h,w),device='cuda',generator=aug_rng)
            if spec['smoothing']:''')
# Correct the distribution used by the earlier mixup screen.
start=source.index("def beta(alpha, generator):")
end=source.index("\n\ndef build_specs",start)
source=source[:start]+"def beta(alpha,generator):\n    return float(np.random.beta(alpha,alpha))\n"+source[end:]
# Use endpoint supervision for fuzzy segmentation labels.
source=source.replace("            if spec['mixup'] and", "            mixed=False\n            if spec['mixup'] and")
source=source.replace("                by = lam * by + (1 - lam) * by[perm]","                mixed=True;second_target=by[perm]")
source=source.replace("            objective = loss(logits, by, spec['focal'])","            objective = lam*loss(logits,by,spec['focal'])+(1-lam)*loss(logits,second_target,spec['focal']) if mixed else loss(logits,by,spec['focal'])\n            if bt is not None:\n                target=(bt/2).sigmoid();z=logits.float()/2\n                entropy=-(target*F.logsigmoid(bt/2)+(1-target)*F.logsigmoid(-bt/2))\n                kl=F.binary_cross_entropy_with_logits(z,target,reduction='none')-entropy\n                weight=1+4*F.max_pool2d(by,7,1,3)\n                objective=objective+2*(kl*weight).sum()/weight.sum()")
# Mixed endpoint targets are also used for the two auxiliary losses.
source=source.replace("            for a in aux:", "            for a in aux:")
# Existing auxiliary target for mixup remains first endpoint; zero auxiliary contribution
# for mixed batches avoids a contradictory hard target.
source=source.replace("objective = objective + .25 *", "objective = objective + (0. if mixed else .25) *")
source=source.replace("            saved = refresh(model, x)","            dropout_flag['on']=False\n            saved = refresh(model, x)")
source=source.replace("    del model, folded, optimizer, scheduler","    if dropout_hook:dropout_hook.remove()\n    del model, folded, optimizer, scheduler")
module={"__name__":"article_recipe","__file__":str(HERE/"recipe.py"),"AdaBound":AdaBound,"patching":patching}
exec(compile(source,str(HERE/"recipe.py"),"exec"),module)
(HERE/"recipe.py").write_text(source)
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"article-new"
OUT.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
raw=np.array(np.load(ROOT/"data/data.npy",mmap_mode="r"),dtype=np.float32).astype(np.float64)
sd=raw.std((1,2),keepdims=True);raw-=raw.mean((1,2),keepdims=True);np.divide(raw,sd,out=raw,where=sd!=0)
x=torch.from_numpy(raw.astype(np.float32)[:,None]).cuda();del raw
y=torch.from_numpy(np.array(np.load(ROOT/"data/label.npy",mmap_mode="r"),dtype=np.float32)[:,None]).cuda()
initial=torch.load(ROOT/"outputs/slurm-1176848/continue/bn_dilate300/best.pt",map_location="cpu",weights_only=False)
module["INITIAL"]=initial
Net=module["Net"];teachers=[]
for width in (24,32):
 model=Net(False,2,False,width).cuda().eval()
 model.load_state_dict(torch.load(ROOT/f"outputs/slurm-1185161/tricks2/width{width}/best.pt",map_location="cpu",weights_only=False)["model"])
 teachers.append(model)
targets=[]
with torch.inference_mode():
 for i in range(0,1280,32):
  bx=x[i:i+32];z=0
  for model in teachers:z=z+model(bx)+model(bx.flip(-1)).flip(-1)
  targets.append((z/4).float())
module["TEACHER"]=torch.cat(targets)
del teachers,targets,model
names=["control","ricap","random_erasing","distillation","hflip_only","batch64_scaled_lr","adabound","mixup_beta","dropout"]
base=module["build_specs"]()[0]
specs=[dict(base,name=n,mixup=.2 if n=="mixup_beta" else 0.) for n in names]
protocol=dict(train=[0,1280],calibration=[1280,1440],audit=[1440,1600],epochs=60,seed=20261121,
 arms=names,initial_checkpoint="outputs/slurm-1176848/continue/bn_dilate300/best.pt",
 teacher="Width24+32 original/hflip mean logits on training images only, Bernoulli KL temperature2 coefficient0.5 with foreground band weight5",
 optimizers="AdamW1e-4 cosine to1e-5; batch64 uses2x LR; AdaBound final_lr0.01 and gamma0.001 with coupled L2",
 selection="Calibration Dice@0.50 only. Trained checkpoint selected even if worse than starting checkpoint; starting baseline compared separately.",
 caveat="Same observed public validation halves, one seed, short fine-tuning screen. Hflip_only is a small augmentation-policy comparison, not a full AutoAugment search.")
(OUT/"protocol.json").write_text(json.dumps(protocol,indent=2))
print("TEACHER_READY",flush=True)
results=[]
for spec in specs:
 results.append(module["run_arm"](spec,OUT,x,y,60,20261121))
 (OUT/"summary.json").write_text(json.dumps(results,indent=2))
print("COMPLETE",flush=True)
