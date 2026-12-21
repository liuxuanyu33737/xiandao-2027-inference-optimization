import argparse,importlib.util
from pathlib import Path
import numpy as np
import torch
from training_helpers import AdaBound,patching
p=argparse.ArgumentParser()
p.add_argument('--initial',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--method',choices=['hflip_only','dropout'],default='hflip_only')
p.add_argument('--epochs',type=int,default=60)
args=p.parse_args()
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
path=Path(__file__).with_name('recipe.py')
spec=importlib.util.spec_from_file_location('recipe',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.AdaBound=AdaBound;m.patching=patching;m.INITIAL=torch.load(args.initial,map_location='cpu',weights_only=False);m.TEACHER=None
a=np.array(np.load('data/data.npy'),dtype=np.float32).astype(np.float64)
sd=a.std((1,2),keepdims=True);a-=a.mean((1,2),keepdims=True);np.divide(a,sd,out=a,where=sd!=0)
x=torch.from_numpy(a.astype(np.float32)[:,None]).cuda()
y=torch.from_numpy(np.array(np.load('data/label.npy'),dtype=np.float32)[:,None]).cuda()
args.output.mkdir(parents=True,exist_ok=False)
s=dict(m.build_specs()[0],name=args.method)
m.run_arm(s,args.output,x,y,args.epochs,20261121)
