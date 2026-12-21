from pathlib import Path
import os,sys,re,json,shutil,subprocess,hashlib
import numpy as np
import torch
from models import *
H=Path(__file__).resolve().parent
OUT=(Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"small-export").resolve();OUT.mkdir(parents=True,exist_ok=True)
SOURCE=Path(os.environ["SMALL_TRAIN_SOURCE"])
sources=[SOURCE]+([Path(os.environ["SMALL_STRONG_SOURCE"])] if os.environ.get("SMALL_STRONG_SOURCE") else [])
def execute(args,**kwargs):
 p=subprocess.run(args,capture_output=True,text=True,timeout=180,**kwargs)
 assert p.returncode==0,(args,p.returncode,p.stderr[-4000:]);return p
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
def geometry(s,ci,co):
 def change(m):
  vals=m[2].split(",");v=ci if m[1]=="CI" else co
  return "static const int "+m[1]+"[]={"+",".join(map(str,v[:len(vals)]))+"};"
 s,n=re.subn(r"static const int (CI|CO)\[\]=\{([^}]+)\};",change,s);assert n==4,n
 return s
def compact(s,spacing=True):
 # One-pass rewrites avoid replacing newly generated offsets again.
 s=re.sub(r"arena\s*\+\s*(\d+)\s*\*\s*plane",lambda m:"arena+"+str({48:32,24:20,12:16,32:28,64:48}.get(int(m[1]),int(m[1])))+"*plane",s)
 s=s.replace("c4=arena+16*plane","c4=arena+18*plane").replace("c4 = arena+16*plane","c4 = arena+18*plane").replace("c4 = arena + 16 * plane","c4 = arena + 18 * plane")
 return s
def install(p,ck):
 blob,ci,co=pack(ck);a,b,c,d=ck["widths"];assert a==16 and c==32 and b<=32 and d<=128
 planes=48+b//4
 (p/"weights/model.bin").write_bytes(blob)
 cpp=p/"csrc"
 for fn in ["prepare_cpu.cpp","host_overlap.cpp","host_early.cpp","unet_np.hip"]:
  f=cpp/fn;s=f.read_text()
  for key,vals in [("kCI",ci),("kCO",co)]:
   s,n=re.subn(r"const int "+key+r"\[kLayers\] = \{[^}]+\}", "const int "+key+"[kLayers] = {"+", ".join(map(str,vals))+"}",s);assert n==1,(fn,key,n)
  if fn=="unet_np.hip":
   s=compact(s)
   for old,new in [
    ("maxpool2(c2, p2, n, 32, 64, 64)",f"maxpool2(c2, p2, n, {b}, 64, 64)"),
    ("maxpool2(c3, p3, n, 64, 32, 32)",f"maxpool2(c3, p3, n, {c}, 32, 32)"),
    ("block(p, 2, p1, tmp, c2, n, 16, 64, 64, 32)",f"block(p, 2, p1, tmp, c2, n, {a}, 64, 64, {b})"),
    ("block(p, 4, p2, tmp, c3, n, 32, 32, 32, 64)",f"block(p, 4, p2, tmp, c3, n, {b}, 32, 32, {c})"),
    ("block(p, 6, p3, tmp, c4, n, 64, 16, 16, 128)",f"block(p, 6, p3, tmp, c4, n, {c}, 16, 16, {d})"),
    ("c4,c3,tmp,c5,n,128,64,64",f"c4,c3,tmp,c5,n,{d},{c},{c}"),
    ("c5,c2,tmp,c6,n,64,32,32",f"c5,c2,tmp,c6,n,{c},{b},{b}"),
    ("c6,c1,tmp,c7,n,32,16,16",f"c6,c1,tmp,c7,n,{b},{a},{a}"),
    ("c6,c1,tmp,c7,hard,32,16,16,hard_ids",f"c6,c1,tmp,c7,hard,{b},{a},{a},hard_ids")]:
     if old not in s:raise AssertionError((fn,"missing",old))
     s=s.replace(old,new)
   shapes=[(1,128),(a,128),(a,64),(b,64),(b,32),(c,32),(c,16),(d,16),(0,0),(d+c,32),(c,32),(0,0),(c+b,64),(b,64),(0,0),(b+a,128),(a,128),(1,128),(a,128)]
   text="size_t buffer_sizes(int64_t n, size_t* sizes) {\n"
   for i,(channels,side) in enumerate(shapes):text+=f"    sizes[{i}] = static_cast<size_t>(n)*{channels}*{side}*{side};\n"
   text+=f"    return static_cast<size_t>(n)*128*128*{planes}+n+1;\n"+"}"
   s,nsub=re.subn(r"size_t buffer_sizes\(int64_t n, size_t\* sizes\) \{.*?^\}",text,s,flags=re.S|re.M);assert nsub==1
   s=s.replace("arena+72*plane","arena+"+str(planes)+"*plane")
  f.write_text(s)
 st=ck["folded"]
 (cpp/"attention_weights.inc").write_text("__device__ __constant__ float qkv_w[]={"+literal(st["att.qkv.weight"].numpy())+"};\n__device__ __constant__ float out_w[]={"+literal(st["att.proj.weight"].numpy())+"};\n")
 (cpp/"readout_values.hip").write_text("__device__ __constant__ float local_w[]={"+literal(st["spatial.weight"].numpy())+"};\n__device__ __constant__ float local_b[]={"+literal(st["spatial.bias"].numpy())+"};\n")
 f=cpp/"attention.hip";s=f.read_text();s=re.sub(r"\b128\b",str(d),s);f.write_text(s)
 native=cpp/"native";f=native/"engine.cpp";s=geometry(f.read_text(),ci,co);s=compact(s)
 assert s.count("1837380")==3,s.count("1837380");s=s.replace("1837380",str(len(blob))).replace("*128*128*72+101","*128*128*"+str(planes)+"+101")
 for old,new in [
 ("pool(c2,p2,n,32,64)",f"pool(c2,p2,n,{b},64)"),
 ("pool(c3,p3,n,64,32)",f"pool(c3,p3,n,{c},32)"),
 ("dispatch(4,a,128,n,1)",f"dispatch(4,a,{d},n,1)"),
 ("mmac(8,32,c4,arena,n,c3,128)",f"mmac(8,32,c4,arena,n,c3,{d})"),
 ("mmac(10,64,c5,arena,n,c2,64)",f"mmac(10,64,c5,arena,n,c2,{c})"),
 ("mmac(12,128,c6,arena+16*plane,n,c1,32)",f"mmac(12,128,c6,arena+16*plane,n,c1,{b})")]:
  assert old in s,old;s=s.replace(old,new)
 f.write_text(s)
 return dict(ci=ci,co=co,parameters=ck["parameters"],weight_bytes=len(blob),arena_mib=planes*100*128*128*4/1048576,widths=ck["widths"])
def main():
 rows={}
 for source in sources:
  r=json.loads((source/"results.json").read_text())
  for name,info in r["results"].items():
   ck=torch.load(info["checkpoint"],map_location="cpu",weights_only=False)
   p=OUT/name/"submission";shutil.copytree(BASE,p,ignore=shutil.ignore_patterns("__pycache__","*.o"))
   meta=install(p,ck)
   for script,args in [("csrc/build.sh",["gfx936"]),("csrc/native/extract_gpu.sh",[]),("csrc/build_native_all.sh",[])]:
    q=execute(["bash",str(p/script)]+args);(OUT/(name+"-"+Path(script).name+".log")).write_text(q.stdout+q.stderr)
   training=p/"training/small_student";training.mkdir()
   for fn in ["models.py","train.py","train_strong.py","export.py"]:shutil.copy2(H/fn,training/fn)
   torch.save(ck,training/"model.pt")
   meta.update(name=name,torch_metrics=info["metrics"],checkpoint=info["checkpoint"],submission=str(p),epoch=ck["epoch"],threshold_shift=ck["logit_shift"])
   (training/"model.json").write_text(json.dumps(meta,indent=2));(p/"SMALL_UNET.md").write_text("Reduced-width U-Net, fixed batch100, folded BN, original HSA SYSTEM host pipeline. Deploy parameters and training checkpoint are recorded under training/small_student/. Training-only auxiliary heads and feature/teacher distillation are not executed at inference. Graph offsets compacted according to live skip connections. No predictions cached. Rebuild: bash csrc/build.sh gfx936; bash csrc/native/extract_gpu.sh; bash csrc/build_native_all.sh. Old teacher/training material is retained as provenance but not used by the inference main.\n")
   rows[name]=meta;print("EXPORTED",name,meta,flush=True)
 (OUT/"results.json").write_text(json.dumps(dict(base=str(BASE),paths={n:v["submission"] for n,v in rows.items()},models=rows),indent=2))
 print("EXPORT_COMPLETE",OUT,flush=True)
if __name__=="__main__":main()
