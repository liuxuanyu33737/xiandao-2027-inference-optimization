"""Export physically narrower weight tensors and compile matching HIP operators."""
import ctypes,hashlib,json,os,re,shutil,socket,statistics,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from prune_fit import SUB,HERE,PLANS,Pipeline,network,base

sys.path.insert(0,str(SUB/"training/mirror_stream"))
import speed
ROOT=Path.cwd()
FIT=ROOT/"outputs/slurm-1188276/fit"
PREV=ROOT/"outputs/slurm-1188178/confirm/full-hip-early-exit.zip"
STAGES=("enc1","enc2","enc3","bridge","dec3","dec2","dec1")
LAYERS=[f"{stage}.{i}" for stage in STAGES for i in (0,2)]+["head"]
OTHER=8192+145+1220+65
def pack(state):
    chunks=[];ci=[];co=[];count=0
    for name in LAYERS:
        w=state[name+".weight"].contiguous().numpy().astype("<f4")
        bias=state[name+".bias"].numpy().astype("<f4")
        o,i,k,_=w.shape
        co.append(o);ci.append(i);count+=w.size+bias.size
        if k==3 and o%16==0 and i%16==0:
            tiles=w.reshape(o//16,16,i//16,4,4,9).transpose(0,2,5,3,1,4).astype("<f2")
            packed=tiles.tobytes()
            chunks.extend((packed,bytes(w.nbytes-len(packed))))
        else:chunks.append(w.tobytes())
        chunks.append(bias.tobytes())
    return b"".join(chunks),ci,co,count
def patch(sub,ci,co):
    for name in ("unet_np.hip","host_overlap.cpp"):
        p=sub/"csrc"/name;s=p.read_text()
        for var,values in (("kCI",ci),("kCO",co)):
            s,n=re.subn(r"const int "+var+r"\[kLayers\] = \{[^}]+\}", "const int "+var+"[kLayers] = {"+", ".join(map(str,values))+"}",s)
            assert n==1
        if name=="unet_np.hip":
            a="tmp, n, ci, h, w, co, 3, 1, 1, layer == 6"
            b="out, n, co, h, w, co, 3, 1, 1, layer == 6"
            assert s.count(a)==1 and s.count(b)==1
            s=s.replace(a,"tmp, n, ci, h, w, kCO[layer], 3, 1, 1, layer == 6")
            s=s.replace(b,"out, n, kCI[layer+1], h, w, co, 3, 1, 1, layer == 6")
        p.write_text(s)
    proc=subprocess.run(["bash",str(sub/"csrc/build.sh"),"gfx936"],capture_output=True,text=True)
    assert proc.returncode==0,proc.stderr[-3000:]
def counts(a,t):
    assert a.shape==t.shape
    return np.stack((2*(a&t).sum((1,2)),a.sum((1,2))+t.sum((1,2))),1)
def q(v):
    a,b=v.sum(0)
    return float(a/b)
def diagnostics(sub,inp,dest):
    code="""import sys,ctypes
from pathlib import Path
import main
main.main(sys.argv[1],sys.argv[2],"cuda:0")
lib=ctypes.CDLL(str(Path(main.__file__).parent/"lib/libpra4swpu_unet.so"))
v=(ctypes.c_int64*2)()
lib.exit_diagnostics.argtypes=[ctypes.POINTER(ctypes.c_int64)]
lib.exit_diagnostics.restype=None
lib.exit_diagnostics(v)
print(*v)
"""
    p=subprocess.run([sys.executable,"-c",code,str(inp),str(dest)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,text=True,timeout=90)
    assert p.returncode==0,p.stderr[-1500:]
    a=np.load(dest);early,late=map(int,p.stdout.split())
    assert early+late==len(a) and a.dtype==np.uint8 and a.max()<=1
    return a,early
def forward_reference(ck,source):
    net=network()
    if ck:
        for name,width in ck["plan"].items():
            seq=getattr(net,name)
            for pos in (0,2):
                key=f"{name}.{pos}";w=ck["model"][key+".weight"]
                old=seq[pos];seq[pos]=torch.nn.Conv2d(w.shape[1],w.shape[0],3,padding=old.padding,dilation=old.dilation).cuda()
        nc=net.state_dict()
        for k,v in ck["model"].items():
            key=k.replace("head.","head.point.") if k.startswith("head.") else k
            nc[key]=v
        net.load_state_dict(nc)
    pipe=Pipeline(net)
    raw=source.astype("f8")
    raw-=raw.mean((1,2),keepdims=True)
    sd=raw.std((1,2),keepdims=True)
    np.divide(raw,sd,out=raw,where=sd!=0)
    ans=[]
    with torch.no_grad():
        for b in torch.from_numpy(raw.astype("f4")[:,None]).split(32):
            f,e,g=pipe(b.cuda());ans.append((torch.where(g,e,f)[:,0]>0).cpu().numpy())
    pipe.close()
    return np.concatenate(ans)
def main():
    out=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"prune"
    fit=json.loads((FIT/"fit.json").read_text())
    names=["original",*PLANS]
    if "--reference" in sys.argv:
        for n in names:
            ck=None if n=="original" else torch.load(FIT/(n+".pt"),weights_only=True,map_location="cpu")
            r=forward_reference(ck,np.load(speed.VAL))
            np.save(out/(n+"-torch.npy"),r)
        return
    out.mkdir(parents=True)
    paths={};rows={};states={}
    initial=torch.load(SUB/"training/mirror_stream/initial-folded.pt",map_location="cpu",weights_only=True)
    y=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
    subprocess.run([sys.executable,__file__,"--reference"],check=True)
    np.save(out/"cal.npy",np.load(speed.VAL,mmap_mode="r")[:160])
    for n in names:
        with zipfile.ZipFile(PREV) as z:z.extractall(out/n)
        sub=out/n/"submission";paths[n]=sub
        ck=torch.load(FIT/(n+".pt"),map_location="cpu",weights_only=True) if n!="original" else None
        states[n]=ck
        binary,ci,co,count=pack(ck["model"] if ck else initial)
        p=sub/"weights/model.bin"
        if ck:
            p.write_bytes(binary);patch(sub,ci,co)
        else:assert p.read_bytes()==binary
        assert p.stat().st_size==4*count
        a,_=speed.run(sub,out/"cal.npy",out/"cal-pred.npy")
        cal=q(counts(a,y[:160]))
        if ck:assert abs(cal-ck["cal"])<.0015,(n,cal,ck["cal"])
        rows[n]=dict(cal=cal,main_params=count,params=count+OTHER,model_bytes=p.stat().st_size,ci=ci,co=co,times=[])
    passing=[n for n in names[1:] if rows[n]["cal"]>=rows["original"]["cal"]-.001]
    chosen=min(passing,key=lambda n:rows[n]["params"]) if passing else max(names[1:],key=lambda n:rows[n]["cal"])
    metrics={}
    for n,sub in paths.items():
        a,e=diagnostics(sub,speed.VAL,out/(n+"-val.npy"))
        b,ep=diagnostics(sub,speed.PUBLIC,out/(n+"-pub.npy"))
        c=counts(a,y);metrics[n]=c
        diff=np.mean(a!=np.load(out/(n+"-torch.npy")))
        assert diff<.001,(n,diff)
        rows[n].update(audit=q(c[160:]),dice=q(c),early320=e,early400=ep,sha320=speed.digest(a),sha400=speed.digest(b),native_torch_pixel_diff=float(diff))
    assert abs(rows["original"]["dice"]-.6669780674748933)<1e-8
    for r in range(9):
        order=names[r%4:]+names[:r%4]
        for n in (order if r%2==0 else order[::-1]):
            a,t=speed.run(paths[n],speed.PUBLIC,out/(n+"-timing.npy"))
            assert speed.digest(a)==rows[n]["sha400"]
            rows[n]["times"].append(t)
    ix=np.random.default_rng(41731).integers(0,320,(3000,320))
    def boot(n):
        a=metrics[n][ix].sum(1)
        return a[:,0]/a[:,1]
    for n,row in rows.items():
        vals=row["times"];row.update(mean=statistics.mean(vals),triples=[statistics.mean(vals[i:i+3]) for i in (0,3,6)],dice_delta_interval=np.quantile(boot(n)-boot("original"),[.025,.975]).tolist())
    report=dict(node=socket.gethostname(),fit=fit,results=rows,calibration_pick=chosen,passing=passing)
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",chosen,{n:(row["params"],row["dice"],row["mean"]) for n,row in rows.items()},flush=True)
if __name__=="__main__":main()
