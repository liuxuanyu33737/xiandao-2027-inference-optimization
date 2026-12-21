"""Adapt the current [SELF_ACCOUNT] HIP backend to a width32 tensor layout and optional model/TTA sum."""
import re,shutil
from pathlib import Path
import numpy as np
import torch
ROOT=Path("[REMOTE_WORK_ROOT]")
FAST=ROOT/"outputs/slurm-1179291/matrix/overlap3io-b100-mmaAll/submission"
LAYERS=[f"{stage}.{i}" for stage in ("enc1","enc2","enc3","bridge","dec3","dec2","dec1") for i in (0,2)]+["head"]
def export(source,target,width):
 state=torch.load(source,map_location="cpu",weights_only=False)["model"]
 vals=[]
 for name in LAYERS:
  w=state[name+".weight"].numpy();b=state[name+".bias"].numpy()
  if width==24:
   co,ci,kh,kw=w.shape;new_co=1 if name=="head" else co*4//3;new_ci=1 if ci==1 else ci*4//3
   packed=np.zeros((new_co,new_ci,kh,kw),np.float32);bias=np.zeros(new_co,np.float32)
   if name=="dec3.0":idx=list(range(192))+list(range(256,352))
   elif name=="dec2.0":idx=list(range(96))+list(range(128,176))
   elif name=="dec1.0":idx=list(range(48))+list(range(64,88))
   else:idx=list(range(ci))
   packed[:co,idx]=w;bias[:co]=b;w,b=packed,bias
  vals.extend((w.astype("<f4").ravel(),b.astype("<f4").ravel()))
 np.concatenate(vals).tofile(target)
def prepare(target,wide):
 shutil.copytree(FAST,target,ignore=shutil.ignore_patterns("__pycache__"))
 if wide:
  p=target/"csrc/unet_np.hip";s=p.read_text()
  for key in ("kCI","kCO"):
   pat=r"(const int "+key+r"\[kLayers\] = \{)([^}]+)(\};)"
   m=re.search(pat,s);assert m
   arr=[int(v.strip()) for v in m.group(2).split(",")]
   arr=[v if v==1 else v*2 for v in arr]
   s=s[:m.start(2)]+", ".join(map(str,arr))+s[m.end(2):]
  def sizes(m):
   i=int(m[1]);c=int(m[2])
   return f"sizes[{i}] = static_cast<size_t>(n) * {c if i in (0,17) else c*2} *"
  s=re.sub(r"sizes\[(\d+)\] = static_cast<size_t>\(n\) \* (\d+) \*",sizes,s)
  pat=r"block\(p, (\d+), (\w+), tmp, (\w+), n, (\d+), (\d+), (\d+), (\d+)\)"
  def blocks(m):
   layer,src,dst,ci,h,w,co=m.groups();ci=int(ci);co=int(co)
   return f"block(p, {layer}, {src}, tmp, {dst}, n, {ci if ci==1 else ci*2}, {h}, {w}, {co*2})"
  s,count=re.subn(pat,blocks,s);assert count==14,count
  s,count=re.subn(r"maxpool2\((\w+), (\w+), n, (\d+), (\d+), (\d+)\)",lambda m:f"maxpool2({m[1]}, {m[2]}, n, {int(m[3])*2}, {m[4]}, {m[5]})",s);assert count==6
  s,count=re.subn(r"upsample_concat\((\w+), (\w+), (\w+), n, (\d+), (\d+), (\d+), (\d+)\)",lambda m:f"upsample_concat({m[1]}, {m[2]}, {m[3]}, n, {int(m[4])*2}, {int(m[5])*2}, {m[6]}, {m[7]})",s);assert count==6
  old="n, 16, 128, 128, 1, 1, 0, 0)";assert s.count(old)==2
  s=s.replace(old,"n, 32, 128, 128, 1, 1, 0, 0)")
  p.write_text(s)
 # Use the original vector host helpers to retain the native NPY parser and normalization.
 old=(ROOT/"outputs/slurm-1176933/verified/bn_dilate300/submission/csrc/host_np.inc").read_text()
 # Obtain overlap normalization helpers with vector allocation replaced by unique_ptr support.
 fast=(FAST/"csrc/host_np.inc").read_text().split('extern "C" int run_inference')[0]
 # The writer here takes a raw pointer, matching the optimized host implementation.
 host=(Path(__file__).with_name("models_host.inc")).read_text().replace("output.data(),n,128,128,error","output.data(),n,128,128,error")
 (target/"csrc/host_np.inc").write_text(fast+host)
def main_source(models,mirror):
 return '''import ctypes
import os
def main(input_path,output_path,device):
 kind,sep,index=device.partition(":")
 if kind!="cuda" or (sep and int(index)!=0):raise ValueError("Requires cuda:0")
 root=os.path.dirname(os.path.realpath(__file__))
 lib=ctypes.CDLL(os.path.join(root,"lib/libpra4swpu_unet.so"))
 fn=lib.run_models
 fn.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.POINTER(ctypes.c_char_p),ctypes.c_int,ctypes.c_int]
 fn.restype=ctypes.c_int
 names=MODELS
 paths=(ctypes.c_char_p*len(names))(*(os.fsencode(os.path.join(root,"weights",p)) for p in names))
 code=fn(os.fsencode(input_path),os.fsencode(output_path),paths,len(names),MIRROR)
 if code:raise RuntimeError(f"Inference failed {code}")
'''.replace("MODELS",repr(models)).replace("MIRROR",str(int(mirror)))
