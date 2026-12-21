"""Native conditional inference with actual compaction and per-process timings."""
import hashlib,json,os,shutil,socket,statistics,subprocess,sys,zipfile
from pathlib import Path
import numpy as np
import torch
from exit_fit import SUB,HERE
sys.path.insert(0,str(SUB/"training/mirror_stream"))
import speed
ROOT=Path.cwd()
FIT=ROOT/"outputs/slurm-1188142/fit"
PREV=ROOT/"outputs/slurm-1187825/attention/full-hip-attention-stream.zip"
def array(name,t):
    return "__device__ __constant__ float "+name+"[]={"+",".join(format(float(v),".9e")+"f" for v in t.flatten())+"};\n"
def compile_cmd(cmd,cwd=None):
    p=subprocess.run(cmd,cwd=cwd,text=True,capture_output=True)
    assert p.returncode==0,p.stderr[-5000:]
def prepare(sub,state):
    cpp=sub/"csrc"
    shutil.copy2(HERE/"exit_ops.hip",cpp)
    h=state["head"]
    (cpp/"exit_weights.inc").write_text(array("low_w",h["low.weight"])+array("low_bias",h["low.bias"])+array("high_w",h["high"])+array("gate_w",state["w"])+array("gate_b",torch.tensor([state["b"]])))
    p=cpp/"fast_edges.hip";s=p.read_text()
    assert s.count("int count,float threshold){")==1 and s.count("out[i]=(z+d)>threshold;")==1
    s=s.replace("int count,float threshold){","int count,float threshold,const int* ids=nullptr){")
    p.write_text(s.replace("out[i]=(z+d)>threshold;","out[(ids?ids[b]:b)*16384+pos]=(z+d)>threshold;"))
    p=cpp/"unet_np.hip";s=p.read_text().replace("kH * kW * 72;","kH * kW * 72 + n + 1;")
    a=s.index('extern "C" int unet_forward_uint8')
    b=s.index('    if (handle == nullptr',a)
    s=s[:a]+'''#include "exit_ops.hip"
extern "C" int unet_forward_ee(void* handle,const float* input,uint8_t* output,
                              int64_t n,float threshold_logit,float gate_cut) {
'''+s[b:]
    a=s.index('    if ((st = upsample_concat(c6, c1',a)
    b=s.index('    if (hipGetLastError()',a)
    s=s[:a]+'''    {
        int hard=static_cast<int>(n);
        int* layout=reinterpret_cast<int*>(arena+72*plane);
        const bool conditional=(gate_cut>-1.e19f && gate_cut<1.e19f);
        if(gate_cut<=-1.e19f)hard=0;
        if(conditional){
            float* scores=arena+32*plane;
            hipLaunchKernelGGL(early_exit::channel_score,dim3(32,n),dim3(256),0,0,c6,scores);
            if(hipGetLastError()!=hipSuccess)return 31;
            hipLaunchKernelGGL(early_exit::partition_images,dim3(1),dim3(128),0,0,scores,layout,static_cast<int>(n),gate_cut);
            if(hipGetLastError()!=hipSuccess || hipMemcpy(&hard,layout,sizeof(int),hipMemcpyDeviceToHost)!=hipSuccess)return 32;
            if(hard<0 || hard>n)return 33;
        }
        early_exit::early_images+=n-hard;
        early_exit::late_images+=hard;
        if(hard<n){
            const int* easy_ids=(hard>0)?layout+1+hard:nullptr;
            hipLaunchKernelGGL(early_exit::early_mask,dim3(16,n-hard),dim3(256),0,0,
                               c1,c6,p->mask,easy_ids,threshold_logit);
            if(hipGetLastError()!=hipSuccess)return 34;
        }
        if(hard>0){
            const int* hard_ids=(hard<n)?layout+1:nullptr;
            if(hard_ids){
                const int count=hard*48*16384;
                hipLaunchKernelGGL(early_exit::compact_upcat,dim3(blocks_for(count)),dim3(256),0,0,c6,c1,cat1,hard_ids,count);
                if(hipGetLastError()!=hipSuccess)return 35;
            }else if((st=upsample_concat(c6,c1,cat1,n,32,16,64,64))!=0)goto done;
            tmp=arena+48*plane;
            if((st=block(p,12,cat1,tmp,c7,hard,48,128,128,16))!=0)goto done;
            hipLaunchKernelGGL(fast_edges::head,dim3(blocks_for(hard*16384)),dim3(256),0,0,
                               c7,p->w[14],p->b[14],p->mask,hard*16384,threshold_logit,hard_ids);
        }
    }
'''+s[b:]
    mark='#include "host_np.inc"'
    s=s.replace(mark,'''extern "C" int unet_forward_uint8(void* handle,const float* input,uint8_t* output,int64_t n,float threshold){
    return unet_forward_ee(handle,input,output,n,threshold,1.e20f);
}
'''+mark)
    p.write_text(s)
    p=cpp/"host_overlap.cpp";s=p.read_text()
    token='int(*)(void*,const float*,uint8_t*,int64_t,float)>(dlsym(library.get(),"unet_forward_uint8"))'
    assert s.count(token)==1
    s=s.replace(token,token.replace("float)>","float,float)>").replace('"unet_forward_uint8"','"unet_forward_ee"'))
    assert s.count("static_cast<int64_t>(bn), threshold_logit);")==1
    p.write_text('#include "exit_config.inc"\n'+s.replace("static_cast<int64_t>(bn), threshold_logit);","static_cast<int64_t>(bn), threshold_logit,exit_cutoff);"))
    set_cut(sub,1.e20,False)
    compile_cmd(["bash",str(cpp/"build.sh"),"gfx936"])
def set_cut(sub,cut,build=True):
    cpp=sub/"csrc"
    (cpp/"exit_config.inc").write_text(f"constexpr float exit_cutoff={cut:.9e}f;\n")
    if build:compile_cmd(["g++","-std=c++17","-O3","-fPIC","-shared","-pthread","host_overlap.cpp","-ldl","-o","../lib/libinput_overlap.so"],cpp)
def inspect(sub,src,dst):
    code="""import ctypes,sys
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
    p=subprocess.run([sys.executable,"-c",code,str(src),str(dst)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,text=True)
    assert p.returncode==0,p.stderr[-1600:]
    early,late=map(int,p.stdout.strip().splitlines()[-1].split())
    a=np.load(dst)
    assert early+late==len(a)
    return a,early
def counts(a,y):
    return np.stack((2*(a&y).sum((1,2)),a.sum((1,2))+y.sum((1,2))),1)
def q(c):
    num,den=c.sum(0)
    return float(num/den)
def main():
    out=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"exit"
    out.mkdir(parents=True)
    state=torch.load(FIT/"exit.pt",map_location="cpu",weights_only=True)
    fit=json.loads((FIT/"fit.json").read_text())
    for n in ("full","never"):
        with zipfile.ZipFile(PREV) as z:z.extractall(out/n)
    prepare(out/"never/submission",state)
    paths={n:out/n/"submission" for n in ("full","never")}
    for n,cut in {"all":-1.e20,**state["cuts"]}.items():
        shutil.copytree(out/"never",out/n)
        paths[n]=out/n/"submission";set_cut(paths[n],cut)
    labels=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
    masks={};rows={};pub={}
    for n,sub in paths.items():
        if n=="full":
            a,_=speed.run(sub,speed.VAL,out/"val-full.npy")
            b,_=speed.run(sub,speed.PUBLIC,out/"pub-full.npy")
            e=p=0
        else:
            a,e=inspect(sub,speed.VAL,out/("val-"+n+".npy"))
            b,p=inspect(sub,speed.PUBLIC,out/("pub-"+n+".npy"))
        c=counts(a,labels)
        masks[n]=a;pub[n]=b
        rows[n]=dict(cal=q(c[:160]),audit=q(c[160:]),dice=q(c),early320=e,early400=p,
                     sha320=speed.digest(a),sha400=speed.digest(b))
    assert abs(rows["full"]["dice"]-.667370285450862)<1e-9
    assert rows["never"]["early400"]==0 and rows["all"]["early400"]==400
    assert np.array_equal(masks["full"],masks["never"]) and np.array_equal(pub["full"],pub["never"])
    assert abs(rows["all"]["cal"]-fit["cal_early"])<.001
    for n in state["cuts"]:
        for group in (masks,pub):
            a=group[n]
            eq0=(a==group["full"]).all((1,2));eq1=(a==group["all"]).all((1,2))
            assert (eq0|eq1).all(),(n,int((~(eq0|eq1)).sum()))
        assert abs(rows[n]["cal"]-fit["rows"][n]["dice"])<.002
    chosen=fit["chosen"]
    # Nine rotated fresh-process timing rounds. Never-exit is a correctness control.
    names=["full","10","25","50","all"]
    for n in names:rows[n]["times"]=[]
    for r in range(9):
        order=names[r%len(names):]+names[:r%len(names)]
        for n in (order if r%2==0 else order[::-1]):
            a,t=speed.run(paths[n],speed.PUBLIC,out/(n+"-timing.npy"))
            assert speed.digest(a)==rows[n]["sha400"]
            rows[n]["times"].append(t)
    for n in names:
        ts=rows[n]["times"];rows[n].update(mean=statistics.mean(ts),triples=[statistics.mean(ts[i:i+3]) for i in (0,3,6)])
    # Verify compaction/scatter on a non-multiple of batch size with both extreme paths.
    odd=np.random.default_rng(3241).normal(size=(103,128,128)).astype("f4");odd[0]=0.
    np.save(out/"odd.npy",odd)
    known={}
    for n in ("full","all",chosen or "10"):
        known[n],_=speed.run(paths[n],out/"odd.npy",out/"odd-pred.npy")
    v=known[chosen or "10"]
    assert (((v==known["full"]).all((1,2)))|((v==known["all"]).all((1,2)))).all()
    report=dict(fit=fit,node=socket.gethostname(),results=rows,selected=chosen,reference="full",time_metric="400 images/new process, rotated nine repetitions")
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",json.dumps(report),flush=True)
if __name__=="__main__":main()
