"""Verify all final students and the original inference package on one DCU."""
import os,sys,json,shutil,subprocess,statistics,socket,hashlib,zipfile,importlib.util
from pathlib import Path
import torch,numpy as np
spec=importlib.util.spec_from_file_location("loss_trial",Path("experiments/loss_20261122/fit.py").resolve())
trial=importlib.util.module_from_spec(spec);spec.loader.exec_module(trial)
from prune_native import pack,diagnostics,counts,q
from exit_fit import Attention,attach
BASE=Path("outputs/slurm-1190144/confirmed/verified/submission").resolve()
sys.path.insert(0,str(BASE/"training/mirror_stream"));import speed
FRESH=Path("outputs/slurm-1194768/fresh")
WARM=Path("outputs/slurm-1194729/student")
OUT=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"verified"
@torch.no_grad()
def reference(ck):
    net=trial.make_net().eval().requires_grad_(False)
    if ck:
        state=net.state_dict()
        for k,v in ck["model"].items():state[k.replace("head.","head.point.") if k.startswith("head.") else k]=v
        net.load_state_dict(state)
        if "spatial" in ck:net.head.spatial.load_state_dict(ck["spatial"])
        if "attention" in ck:
            net.bridge._forward_hooks.clear()
            adapter=Attention(ck["attention_scale"]).cuda().eval();adapter.load_state_dict(ck["attention"]);attach(net,adapter)
    raw=np.load(speed.VAL).astype("f8");raw-=raw.mean((1,2),keepdims=True);sd=raw.std((1,2),keepdims=True);np.divide(raw,sd,out=raw,where=sd!=0)
    result=[]
    for b in torch.from_numpy(raw.astype("f4")[:,None]).split(32):result.append((net(b.cuda())[:,0]>0).cpu().numpy())
    return np.concatenate(result)
def array(name,value):
    return "__device__ __constant__ float "+name+"[]={"+",".join(f"{v:.9e}f" for v in value.flatten().tolist())+"};\n"
def prepare(name,ck):
    sub=OUT/name/"submission";shutil.copytree(BASE,sub,ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(BASE.parent/"requirements.txt",sub.parent)
    if ck:
        data,ci,co,count=pack(ck["model"]);assert len(data)==(BASE/"weights/model.bin").stat().st_size
        (sub/"weights/model.bin").write_bytes(data)
    (sub/"csrc/exit_config.inc").write_text("constexpr float exit_cutoff=1.0e20f;\n")
    if ck and "attention" in ck:
        (sub/"csrc/attention_weights.inc").write_text(array("qkv_w",ck["attention"]["qkv.weight"]*ck["attention_scale"])+array("out_w",ck["attention"]["project.weight"]))
        (sub/"csrc/readout_values.hip").write_text(array("local_w",ck["spatial"]["weight"])+array("local_b",ck["spatial"]["bias"]))
        torch.save(dict(weights=ck["attention"],scale=ck["attention_scale"],seed=ck["seed"],epoch=ck["epoch"],cal=ck["cal"]),sub/"training/attention/attention.pt")
        torch.save(dict(kind="neighbor",model=ck["spatial"],mix=1.,offset=0.),sub/"training/mirror_stream/readout.pt")
        r=subprocess.run(["bash",str(sub/"csrc/build.sh"),"gfx936"],capture_output=True,text=True)
    else:
        r=subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared","-pthread",str(sub/"csrc/host_overlap.cpp"),"-ldl","-o",str(sub/"lib/libinput_overlap.so")],capture_output=True,text=True)
    assert r.returncode==0,r.stderr[-3000:]
    return sub
def main():
    OUT.mkdir(parents=True)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    fresh=json.loads((FRESH/"results.json").read_text());warm=json.loads((WARM/"results.json").read_text())
    choices={r["name"]:r for r in fresh["rows"]}
    warm_best=max(warm["rows"],key=lambda r:r["best_cal"]);choices["finetuned"]=warm_best
    checkpoints={n:torch.load(r["checkpoint"],map_location="cpu",weights_only=True) for n,r in choices.items()}
    paths={"base":BASE,"base_full":prepare("base_full",None)}
    np.save(OUT/"base_full-torch.npy",reference(None))
    for name,ck in checkpoints.items():
        paths[name]=prepare(name,ck);np.save(OUT/(name+"-torch.npy"),reference(ck))
    y=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
    rows={};per_image={}
    for name,sub in paths.items():
        a,e=diagnostics(sub,speed.VAL,OUT/(name+"320.npy"));b,ep=diagnostics(sub,speed.PUBLIC,OUT/(name+"400.npy"))
        c=counts(a,y);per_image[name]=c
        tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum())
        row=dict(dice=q(c),cal=q(c[:160]),audit=q(c[160:]),precision=tp/(tp+fp),recall=tp/(tp+fn),early320=e,early400=ep,sha320=speed.digest(a),sha400=speed.digest(b))
        if name!="base":
            row["native_torch_pixel_difference"]=float(np.mean(a!=np.load(OUT/(name+"-torch.npy"))))
            assert row["native_torch_pixel_difference"]<.001,(name,row)
        if name in checkpoints:row.update(epoch=checkpoints[name]["epoch"],kind=checkpoints[name]["kind"],kd=checkpoints[name]["kd"],seed=checkpoints[name]["seed"])
        rows[name]=row;print("CHECK",name,row,flush=True)
    times={n:[] for n in rows};names=list(rows)
    for i in range(12):
        order=names[i%len(names):]+names[:i%len(names)]
        for name in order if i%2==0 else order[::-1]:
            a,t=speed.run(paths[name],speed.PUBLIC,OUT/"timing.npy")
            assert speed.digest(a)==rows[name]["sha400"];times[name].append(t)
    for n,v in times.items():rows[n].update(mean=statistics.mean(v),times=v,triples=[statistics.mean(v[i:i+3]) for i in (0,3,6,9)])
    selected=max(choices,key=lambda n:rows[n]["cal"])
    passing=rows[selected]["cal"]>max(rows["base"]["cal"],rows["base_full"]["cal"])+.0005 and rows[selected]["dice"]>rows["base"]["dice"]+.0005 and rows[selected]["audit"]>=rows["base"]["audit"]
    adopted=selected if passing else "base"
    ids=np.random.default_rng(9131).integers(0,320,(4000,320));b=per_image["base"][ids].sum(1);s=per_image[selected][ids].sum(1);delta=s[:,0]/s[:,1]-b[:,0]/b[:,1]
    report=dict(node=socket.gethostname(),teacher=fresh["teacher"],warm_student=warm,fresh_student=fresh,results=rows,selected=selected,adopted=adopted,delta95=[float(v) for v in np.quantile(delta,[.025,.975])],note="Selection on calibration. Public audit reused. Fresh comparison uses one matched seed. Full forward mode replaces old Early Exit. Training BN is folded, auxiliary heads removed.",rule="Require native calibration +0.0005 over legacy/full baseline, all320 +0.0005, no audit loss.")
    for n in (1,17,103):
        x=np.random.default_rng(n).normal(size=(n,128,128)).astype("f4");x[0]=0
        src=OUT/("odd"+str(n)+".npy");np.save(src,x)
        a,_=speed.run(paths[adopted],src,OUT/"odd.npy");assert a.shape==x.shape
    if adopted!="base":
        ck=checkpoints[adopted];material=paths[adopted]/"training/teacher_upgrade_20261123";material.mkdir()
        for f in ("teacher.py","teacher_widen.py","widen.py","finalize_teacher.py","student.py","fresh_student.py","verify_fresh.py"):shutil.copy2(Path(__file__).parent/f,material/f)
        torch.save(ck,material/"selected-student.pt")
        (material/"selection.json").write_text(json.dumps(report,indent=2))
        (material/"README.md").write_text("Improved training-only teacher ensemble and student comparison. Exact selected student checkpoint included. BN folded before inference; auxiliary heads removed. Full-forward deployment disables old Early Exit using exit_cutoff=1e20. Trainable attention/spatial readout are exported to csrc/attention_weights.inc and csrc/readout_values.hip. Main weights are in model.bin. Rebuild with bash submission/csrc/build.sh gfx936 after loading DTK. Training source references the original account project paths and teacher checkpoints recorded in selection.json. Public audit reused; fresh-training comparison has one matched seed.\n")
        archive=OUT/"full-hip-strong-teacher-student.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in sorted(paths[adopted].parent.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:z.write(p,p.relative_to(paths[adopted].parent))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None;z.extractall(OUT/"checked")
        for src,tag in ((speed.PUBLIC,"400"),(speed.VAL,"320")):
            a,_=speed.run(OUT/"checked/submission",src,OUT/"checked.npy");assert speed.digest(a)==rows[adopted]["sha"+tag]
        report["archive"]=dict(name=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",adopted,{n:(r["dice"],r["mean"]) for n,r in rows.items()},flush=True)
if __name__=="__main__":main()
