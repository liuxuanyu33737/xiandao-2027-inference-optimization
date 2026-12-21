from pathlib import Path
import os,json,importlib.util
import torch
from torch import nn
import train
from models import teacher as current_teacher,BASE
R=json.loads(Path("outputs/slurm-1194684/teacher/results.json").read_text())
spec=importlib.util.spec_from_file_location("small_teacher_recipe",BASE/"training/mirror_stream/recipe.py")
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)
class Strong(nn.Module):
 def __init__(self):
  super().__init__();self.reference=current_teacher();self.members=nn.ModuleList();self.weights=[]
  for name,weight in R["ensemble"].items():
   ck=torch.load(R["checkpoints"][name],map_location="cpu",weights_only=False)
   width=ck.get("width",24 if name=="old24" else 32)
   m=recipe.Net(False,2,False,width).cuda().eval();m.load_state_dict(ck["model"]);self.members.append(m);self.weights.append(weight)
  self.eval().requires_grad_(False)
 @property
 def blocks(self):return self.reference.blocks
 @property
 def att(self):return self.reference.att
 @property
 def point(self):return self.reference.point
 @property
 def spatial(self):return self.reference.spatial
 def forward(self,x,features=False):
  z=None
  for m,w in zip(self.members,self.weights):
   a=.5*w*(m(x)+m(x.flip(-1)).flip(-1));z=a if z is None else z+a
  if features:
   _,f=self.reference(x,True);return z,f
  return z
train.teacher=Strong
os.environ["SMALL_ARM"]="small17_kd"
os.environ["SMALL_SUFFIX"]="_strong"
os.environ["SMALL_EXPECTED_TEACHER_DICE"]=str(R["metrics"][R["chosen"]]["all320"]["dice"])
os.environ["SMALL_EPOCHS"]="200"
if __name__=="__main__":train.main()
