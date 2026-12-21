"""Export learned readouts and test accuracy using the actual native entry point."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import torch
import mirror
import speed

HERE=Path(__file__).resolve().parent
def literal(a):
    return ",".join(format(float(v),".9e")+"f" for v in a.reshape(-1))
def install(sub,state):
    kind=state["kind"]
    d=state["model"]
    weight=d["weight"].numpy()
    bias=d["bias"].numpy()
    # Absorb both the validation-calibrated threshold and mixing coefficient.
    scale=np.float32(state["mix"])
    b=scale*bias-np.float32(state["offset"])
    w=scale*weight
    if kind=="point":
        p=sub/"weights/model.bin"
        raw=bytearray(p.read_bytes())
        head=np.frombuffer(raw,dtype="<f4",count=17,offset=len(raw)-68)
        head[:16]+=w.ravel()
        head[16]+=b[0]
        p.write_bytes(raw)
        return
    cpp=sub/"csrc"
    header=cpp/"readout_values.hip"
    header.write_text("__device__ __constant__ float local_w[]={"+literal(w)+"};\n"
                      "__device__ __constant__ float local_b[]={"+literal(b)+"};\n")
    p=cpp/"fast_edges.hip"
    s=p.read_text()
    assert s.count("__global__ void head(")==1
    s=s.replace("__global__ void head(",'#include "readout_values.hip"\n__global__ void head(')
    old="        out[i]=z>threshold;"
    assert s.count(old)==1
    if kind=="phase":
        impl="""        const int phase=((pos/128)&1)*2+(pos&1);
        float d=local_b[phase];
        #pragma unroll
        for(int c=0;c<16;++c)d+=in[(b*16+c)*16384+pos]*local_w[phase*16+c];
"""
    elif kind=="neighbor":
        impl="""        const int x=pos%128,y=pos/128;
        float d=local_b[0];
        const bool interior=x>0 && x<127 && y>0 && y<127;
        #pragma unroll
        for(int c=0;c<16;++c){
            const float* plane=in+(b*16+c)*16384;
            #pragma unroll
            for(int ky=-1;ky<=1;++ky){
                #pragma unroll
                for(int kx=-1;kx<=1;++kx){
                    if(interior || (unsigned(y+ky)<128 && unsigned(x+kx)<128))
                        d+=plane[pos+ky*128+kx]*local_w[c*9+(ky+1)*3+(kx+1)];
                }
            }
        }
"""
    else:raise ValueError(kind)
    p.write_text(s.replace(old,impl+"        out[i]=(z+d)>threshold;"))
    proc=subprocess.run(["bash",str(cpp/"build.sh"),"gfx936"],capture_output=True,text=True,timeout=180)
    assert proc.returncode==0,proc.stderr[-2500:]

def main():
    root=Path.cwd()
    out=root/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"pixel"
    out.mkdir(parents=True)
    study=root/"outputs/slurm-1186306/readout"
    names=("point","phase","neighbor")
    saved={n:torch.load(study/(n+".pt"),weights_only=True) for n in names}
    saved["threshold"]=dict(kind="point",model={k:torch.zeros_like(v) for k,v in saved["point"]["model"].items()},mix=0.,offset=-.15)
    prior=root/"outputs/slurm-1186276/package/full-hip-mirror-fast.zip"
    labels=np.load("data/label.npy",mmap_mode="r")[1280:1600].astype(bool)
    cal=out/"cal.npy"
    np.save(cal,np.load(speed.VAL,mmap_mode="r")[:160])
    def dice(a,b):return 2*int((a&b).sum())/int(a.sum()+b.sum())
    report={}
    paths={}
    for n in ("original","threshold",*names):
        with zipfile.ZipFile(prior) as z:z.extractall(out/n)
        sub=out/n/"submission"
        if n in saved:install(sub,saved[n])
        paths[n]=sub
        a,_=speed.run(sub,cal,out/(n+"-cal.npy"))
        report[n]=dict(cal=dice(a,labels[:160]))
        if n in names:
            assert abs(report[n]["cal"]-saved[n]["calibration"])<.001,(n,report[n],saved[n]["calibration"])
    best=max(report,key=lambda n:report[n]["cal"])
    for n,sub in paths.items():
        a,_=speed.run(sub,speed.VAL,out/(n+"-val.npy"))
        report[n].update(audit=dice(a[160:],labels[160:]),dice=dice(a,labels),sha320=speed.digest(a))
    accepted=best!="original" and report[best]["audit"]>report["original"]["audit"] and report[best]["dice"]>report["original"]["dice"]
    chosen=best if accepted else "original"
    sub=paths[chosen]
    if accepted:
        extra=sub/"training/mirror_stream"
        for f in ("readout.py","heads_native.py"):shutil.copy2(HERE/f,extra/f)
        torch.save(mirror.initial(),extra/"initial-folded.pt")
        p=extra/"mirror.py"
        s=p.read_text()
        s=s.replace("    rawdir=Path(", '    if (HERE/"initial-folded.pt").exists():\n        return torch.load(HERE/"initial-folded.pt",weights_only=True)\n    rawdir=Path(')
        p.write_text(s)
        torch.save(saved[best],extra/"readout.pt")
        (extra/"readout-selection.json").write_text(json.dumps({k:v for k,v in saved[best].items() if k!="model"},indent=2))
        with (sub/"training/README.md").open("a") as f:
            f.write("\nThe final pixel classifier is "+best+". Use readout.py with the official data directory and the included initial-folded.pt, then apply heads_native.install to an unmodified mirror/stream submission with the resulting checkpoint. The selected readout.pt is included under training/mirror_stream.\n")
    archive=out/"full-hip-pixel-fast.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(sub.parent.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:z.write(p,p.relative_to(sub.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(out/"tested")
    tiny=np.random.default_rng(837).normal(size=(101,128,128)).astype("f4")
    tiny[0]=2.
    np.save(out/"odd.npy",tiny)
    for tag,src in (("odd",out/"odd.npy"),("public",speed.PUBLIC),("val",speed.VAL)):
        a,_=speed.run(out/"tested/submission",src,out/"test.npy")
        b,_=speed.run(sub,src,out/"unpacked.npy")
        assert np.array_equal(a,b)
        report[chosen][tag+"_sha"]=speed.digest(a)
    summary=dict(rows=report,calibration_best=best,accepted=accepted,chosen=chosen)
    (out/"results.json").write_text(json.dumps(summary,indent=2))
    print("DONE",json.dumps(summary),flush=True)
if __name__=="__main__":main()
