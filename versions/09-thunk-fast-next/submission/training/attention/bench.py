"""Publish three-way timing and parity tests for the gfx936 attention experiment."""
import ctypes,hashlib,json,os,shutil,socket,statistics,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from fit import Attention,base
HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
sys.path.insert(0,str(base.ASSETS))
import speed
FIT=ROOT/"outputs/slurm-1187794/fit"
PREV=ROOT/"outputs/slurm-1186392/neighbor/full-hip-neighbor-fast.zip"
def coefficients(state):
    weights=state["weights"]
    def define(name,a):
        values=",".join(format(float(x),".9e")+"f" for x in a.reshape(-1))
        return "__device__ __constant__ float "+name+"[]={"+values+"};\n"
    return define("qkv_w",weights["qkv.weight"]*state["scale"])+define("out_w",weights["project.weight"])
def build(sub,state,stream):
    cpp=sub/"csrc"
    shutil.copy2(HERE/"attention.hip",cpp)
    (cpp/"attention_weights.inc").write_text(coefficients(state))
    p=cpp/"unet_np.hip"
    s=p.read_text()
    a='extern "C" int unet_forward('
    assert s.count(a)==1
    s=s.replace(a,('#define FAULT_STREAMING\n' if stream else '')+'#include "attention.hip"\n'+a)
    a="    if ((st = upsample_concat(c4, c3, cat3, n, 128, 64, 16, 16)) != 0) goto done;"
    assert s.count(a)==2
    p.write_text(s.replace(a,"    if ((st = fault_attention::apply(c4, arena, static_cast<int>(n))) != 0) goto done;\n"+a))
    proc=subprocess.run(["bash",str(cpp/"build.sh"),"gfx936"],capture_output=True,text=True)
    assert proc.returncode==0,proc.stderr[-4000:]
def check_device(path,state):
    lib=ctypes.CDLL(str(path/"lib/libpra4swpu_unet.so"))
    fn=lib.fault_attention_device
    fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
    fn.restype=ctypes.c_int
    adapter=Attention(state["scale"]).eval().cuda()
    adapter.load_state_dict(state["weights"])
    torch.manual_seed(9317)
    out={}
    with torch.no_grad():
        for n in (1,17,100):
            x=torch.randn(n,128,16,16,device="cuda")/state["scale"]
            ref=adapter(x)
            work=x.clone()
            tmp=torch.empty(n*(64*256+256*256),device="cuda")
            torch.cuda.synchronize()
            assert fn(work.data_ptr(),tmp.data_ptr(),n)==0
            torch.cuda.synchronize()
            delta=(ref-work).abs()
            torch.testing.assert_close(work,ref,rtol=1e-4,atol=.0004)
            times=[]
            for _ in range(9):
                work.copy_(x)
                start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                start.record()
                assert fn(work.data_ptr(),tmp.data_ptr(),n)==0
                end.record();end.synchronize()
                times.append(start.elapsed_time(end))
            out[n]=dict(max_abs=float(delta.max()),median_ms=statistics.median(times))
    return out
def counts(a,t):
    assert a.shape==t.shape
    return np.stack((2*(a&t).sum((1,2)),a.sum((1,2))+t.sum((1,2))),1)
def q(v):
    a,b=v.sum(0)
    return float(a/b)
def main():
    out=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"attention"
    fit=json.loads((FIT/"fit.json").read_text())
    state=torch.load(FIT/(str(fit["selected"])+".pt"),map_location="cpu",weights_only=True)
    if "--device" in sys.argv:
        (out/"device.json").write_text(json.dumps({n:check_device(out/n/"submission",state) for n in ("dense","stream")},indent=2))
        return
    out.mkdir(parents=True)
    assert hashlib.sha256(PREV.read_bytes()).hexdigest()=="d51624f2b67be24d0b91e4aa695669cb0c5207ca2cc208f1aafc3d3407e1f3a2"
    paths={}
    for n in ("current","dense","stream"):
        with zipfile.ZipFile(PREV) as z:z.extractall(out/n)
        paths[n]=out/n/"submission"
        if n!="current":build(paths[n],state,n=="stream")
    subprocess.run([sys.executable,__file__,"--device"],check=True)
    truth=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
    rows={}
    per={}
    masks={}
    for n,sub in paths.items():
        a,_=speed.run(sub,speed.VAL,out/(n+"-val.npy"))
        v=counts(a,truth)
        per[n]=v;masks[n]=a
        rows[n]=dict(dice=q(v),calibration=q(v[:160]),audit=q(v[160:]),times=[])
    assert abs(rows["current"]["dice"]-.6660181115034469)<1e-9
    assert abs(rows["stream"]["calibration"]-state["cal"])<.001
    val_diff=int((masks["dense"]!=masks["stream"]).sum())
    assert val_diff<.0001*truth.size
    names=list(paths)
    for r in range(9):
        order=names[r%3:]+names[:r%3]
        for n in (order if r%2==0 else order[::-1]):
            a,t=speed.run(paths[n],speed.PUBLIC,out/(n+f"-{r}.npy"))
            sha=speed.digest(a)
            assert a.shape==(400,128,128) and rows[n].setdefault("sha400",sha)==sha
            rows[n]["times"].append(t)
    for row in rows.values():
        ts=row["times"]
        row.update(mean=statistics.mean(ts),triples=[statistics.mean(ts[i:i+3]) for i in (0,3,6)])
    public_diff=int((np.load(out/"stream-0.npy")!=np.load(out/"dense-0.npy")).sum())
    assert public_diff<.0001*400*128*128
    idx=np.random.default_rng(817).integers(0,320,(4000,320))
    v=per["stream"][idx].sum(1);u=per["current"][idx].sum(1)
    interval=np.quantile(v[:,0]/v[:,1]-u[:,0]/u[:,1],[.025,.975]).tolist()
    report=dict(node=socket.gethostname(),chosen_seed=fit["selected"],chosen_epoch=state["epoch"],fit=fit,
        probe=json.loads((ROOT/"outputs/slurm-1187286/probe/results.json").read_text()),device=json.loads((out/"device.json").read_text()),
        results=rows,mask_diff320=val_diff,mask_diff400=public_diff,paired_interval_vs_current=interval,
        protocol="Frozen width-16 plus neighbor readout. One residual single-head attention block. Two training seeds, selected on calibration 160 only. Custom FP32 HIP kernels, no upstream flash library. Public validation split reused.")
    # Keep the streaming version as a separate candidate when it improves validation Dice.
    if rows["stream"]["dice"]>rows["current"]["dice"]:
        sub=paths["stream"]
        extra=sub/"training/attention"
        extra.mkdir()
        for name in ("fit.py","attention.hip","bench.py","probe.py"):shutil.copy2(HERE/name,extra/name)
        shutil.copy2(HERE.parent/"maxup_20261121/train.py",extra/"train.py")
        torch.save(state,extra/"attention.pt")
        (extra/"fit.json").write_text(json.dumps(fit,indent=2))
        with (sub/"training/README.md").open("a") as f:
            f.write("\nOptional attention candidate: train the frozen base plus adapter with attention/fit.py on one DCU and official data/. The exported attention.pt corresponds to the calibration-selected seed and epoch in fit.json. Recreate csrc/attention_weights.inc with bench.coefficients(torch.load(checkpoint, map_location='cpu', weights_only=True)), then run bash submission/csrc/build.sh gfx936. Single head, 256 tokens, dimension 16, scale 0.25, noncausal. The native kernel uses tiled online softmax.\n")
        archive=out/"full-hip-attention-stream.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
            for f in sorted(sub.parent.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:z.write(f,f.relative_to(sub.parent))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(out/"checked")
        a,_=speed.run(out/"checked/submission",speed.PUBLIC,out/"archive-check.npy")
        assert speed.digest(a)==rows["stream"]["sha400"]
        report.update(archive=archive.name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",rows,"different pixels",val_diff,public_diff,flush=True)
if __name__=="__main__":main()
