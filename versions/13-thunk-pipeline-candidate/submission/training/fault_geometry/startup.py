"""Test overlapping HIP library loading with C++ input preparation."""
import hashlib,json,os,shutil,socket,statistics,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np

root=Path.cwd()
out=root/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"startup"
out.mkdir(parents=True)
prior=root/"outputs/slurm-1186062/native"
src=(prior/"grid_blend/submission").resolve()
sources={"grid":src}
def variant(name,flags):
    sub=out/name/"submission"
    shutil.copytree(src,sub)
    shutil.copy2(src.parent/"requirements.txt",sub.parent/"requirements.txt")
    host=(sub/"csrc/host_np.inc").read_text()
    hip=(sub/"csrc/unet_np.hip").read_text()
    constants=hip[hip.index("constexpr int kLayers"):hip.index("struct Weights")]
    needle='const char* weights_path) {'
    assert host.count(needle)==1
    host=host.replace(needle,'const char* weights_path, const char* module_path) {')
    init='''
    std::unique_ptr<void,decltype(&dlclose)> library(dlopen(module_path, FLAGS | RTLD_LOCAL | RTLD_NODELETE), &dlclose);
    if (!library) { std::fprintf(stderr,"HIP load failed %s\\n",dlerror()); return 20; }
    const auto unet_create_packed = reinterpret_cast<void*(*)(const float*)>(dlsym(library.get(),"unet_create_packed"));
    const auto unet_forward_uint8 = reinterpret_cast<int(*)(void*,const float*,uint8_t*,int64_t,float)>(dlsym(library.get(),"unet_forward_uint8"));
    const auto unet_destroy = reinterpret_cast<void(*)(void*)>(dlsym(library.get(),"unet_destroy"));
    if (!unet_create_packed || !unet_forward_uint8 || !unet_destroy) return 21;
'''
    marker='    void* handle = unet_create_packed(weight_buf.data());'
    assert host.count(marker)==1
    host=host.replace(marker,init.replace("FLAGS",flags)+marker)
    (sub/"csrc/host_overlap.cpp").write_text('#include <dlfcn.h>\nnamespace {\n'+constants+'}\n'+host)
    cmd='"'+'$'+'{CXX:-g++}" -std=c++17 -O3 -fPIC -shared -pthread host_overlap.cpp -ldl -o ../lib/libinput_overlap.so'
    with (sub/"csrc/build.sh").open("a") as f:f.write("\n"+cmd+"\n")
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared","-pthread","host_overlap.cpp","-ldl","-o","../lib/libinput_overlap.so"],cwd=sub/"csrc",check=True)
    p=sub/"main.py"
    s=p.read_text()
    assert s.count("lib/libpra4swpu_unet.so")==1 and s.count("*3")==1
    s=s.replace("lib/libpra4swpu_unet.so","lib/libinput_overlap.so").replace("*3","*4").replace('"weights/model.bin")))','"weights/model.bin")), os.fsencode(os.path.join(root, "lib/libpra4swpu_unet.so")))')
    p.write_text(s)
    sources[name]=sub
variant("overlap_now","RTLD_NOW")
variant("overlap_lazy","RTLD_LAZY")

def predict(sub,inp,dest):
    start=time.perf_counter()
    p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(inp),str(dest)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
    t=time.perf_counter()-start
    assert p.returncode==0,(p.returncode,sub,p.stderr[-1500:])
    a=np.load(dest)
    return hashlib.sha256(a.tobytes()).hexdigest(),t
rng=np.random.default_rng(73317)
tiny=rng.normal(size=(3,128,128)).astype("f4")
tiny[0]=2.
np.save(out/"tiny.npy",tiny)
for inp in (out/"tiny.npy",root/"outputs/slurm-1171973/learn570-verified/validation320.npy"):
    ref=None
    for n,s in sources.items():
        digest,_=predict(s,inp,out/(n+".npy"))
        if ref is None:ref=digest
        assert digest==ref
inp=root/"outputs/slurm-1144808/public400.npy"
res=json.loads((prior/"results.json").read_text())["results"]["grid_blend"]
samples={n:[] for n in sources}
names=list(sources)
for r in range(6):
    order=names[r%3:]+names[:r%3]
    if r>=3:order=order[::-1]
    for n in order:
        digest,t=predict(sources[n],inp,out/(n+"-400.npy"))
        assert digest==res["400_sha256"]
        samples[n].append(t)
groups={n:[statistics.mean(s[:3]),statistics.mean(s[3:])] for n,s in samples.items()}
best=min(samples,key=lambda n:statistics.mean(samples[n]))
consistent=best!="grid" and all(a<b for a,b in zip(groups[best],groups["grid"]))
archive=None
if consistent:
    sub=sources[best]
    shutil.copy2(__file__,sub/"training/fault_geometry/startup.py")
    with (sub/"training/README.md").open("a") as f:
        f.write("\nThe CPU-only host_overlap.cpp starts input preparation while the HIP module loads. The same build.sh builds both libraries.\n")
    archive=out/("full-hip-grid-"+best+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(sub.parent.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:z.write(f,f.relative_to(sub.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(out/"verified")
    assert predict(out/"verified/submission",inp,out/"verified.npy")[0]==res["400_sha256"]
report=dict(node=socket.gethostname(),samples=samples,three_run_means=groups,mean={n:statistics.mean(v) for n,v in samples.items()},best=best,consistent=consistent,archive=archive.name if archive else None)
(out/"results.json").write_text(json.dumps(report,indent=2))
print("DONE",report)
