"""Benchmark bit-identical output and optional streamed output on a single DCU."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np

HERE=Path(__file__).resolve().parent
PREVIOUS=Path("outputs/slurm-1186090/startup/full-hip-grid-overlap_now.zip").resolve()
PUBLIC=Path("outputs/slurm-1144808/public400.npy").resolve()
VAL=Path("outputs/slurm-1171973/learn570-verified/validation320.npy").resolve()
def patch(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def prepare(sub,kernels,stream):
    cpp=sub/"csrc"
    if kernels:
        shutil.copy2(HERE/"fast_edges.hip",cpp)
        p=cpp/"unet_np.hip"
        s=patch(p.read_text(),"int blocks_for(int64_t total)",'#include "fast_edges.hip"\n\nint blocks_for(int64_t total)')
        mark="    if (k == 3 && ci % 16 == 0"
        s=patch(s,mark,'''    if (ci==1 && co==16 && k==3 && h==128 && w_==128 && pad==1 && relu && dilation==1){
        hipLaunchKernelGGL(fast_edges::first,dim3(64,4,static_cast<unsigned>(n)),dim3(256),0,0,in,w,b,out);
        return static_cast<int>(hipGetLastError());
    }
'''+mark)
        first=s.index('    hipLaunchKernelGGL(upsample_concat_kernel')
        last=s.index('    return static_cast<int>(hipGetLastError());',first)
        original=s[first:last]
        branches=[]
        for ca,cb,size in ((128,64,16),(64,32,32),(32,16,64)):
            branches.append(f"if(ca=={ca} && cb=={cb} && h=={size} && w=={size}) {{\n"
                f"        hipLaunchKernelGGL((fast_edges::upcat<{ca},{cb},{size}>),dim3(blocks_for(total)),dim3(256),0,0,low,skip,out,static_cast<int>(total));\n    }}")
        s=s[:first]+"    "+" else ".join(branches)+" else {\n"+original+"    }\n"+s[last:]
        start=s.index('    if ((st = conv(c7',s.index('extern "C" int unet_forward_uint8'))
        end=s.index('    if (hipGetLastError()',start)
        s=s[:start]+'''    hipLaunchKernelGGL(fast_edges::head,dim3(blocks_for(sizes[17])),dim3(256),0,0,
                       c7,p->w[14],p->b[14],p->mask,static_cast<int>(sizes[17]),threshold_logit);
'''+s[end:]
        p.write_text(s)
    if stream:
        shutil.copy2(HERE/"stream.inc",cpp)
        p=cpp/"host_overlap.cpp"
        s=patch(p.read_text(),'extern "C" int run_inference','#include "stream.inc"\n\nextern "C" int run_inference')
        s=patch(s,"    const float threshold_logit = 0.0f;",'''    MaskOutput sink;
    if(!sink.open(output_path,n,h,w)){unet_destroy(handle);return 15;}
    std::future<bool> previous;
    const float threshold_logit = 0.0f;''')
        s=patch(s,"        if (status != 0) break;",'''        if (status != 0) break;
        if(previous.valid() && !previous.get()){status=15;break;}
        previous=launch_input([&sink,&output,offset,bn,image](){
            return sink.append(output.get()+offset*image,bn*image);
        });''')
        s=patch(s,"    if (status != 0) {","    if(previous.valid() && !previous.get())return 15;\n    if (status != 0) {")
        s=patch(s,"if (!write_npy_u8(output_path, output.get(), n, h, w, error))","if (!sink.finish(output_path))")
        p.write_text(s)
    result=subprocess.run(["bash",str(cpp/"build.sh"),"gfx936"],capture_output=True,text=True)
    assert result.returncode==0,result.stderr[-3500:]
def run(sub,src,dest):
    start=time.perf_counter()
    result=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(src),str(dest)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
    elapsed=time.perf_counter()-start
    assert result.returncode==0,(result.returncode,result.stderr[-2000:])
    a=np.load(dest)
    assert a.dtype==np.uint8 and a.max()<=1 and a.shape==np.load(src,mmap_mode="r").shape
    return a,elapsed
def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
def main():
    out=(Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"speed").resolve()
    out.mkdir(parents=True)
    options={"original":(False,False),"stream":(False,True),"kernels":(True,False),"both":(True,True)}
    tiny=np.random.default_rng(55).normal(size=(5,128,128)).astype("f4")
    tiny[1]=0
    np.save(out/"tiny.npy",tiny)
    refs={}
    samples={}
    rejected={}
    for n,(k,s) in options.items():
        with zipfile.ZipFile(PREVIOUS) as archive:archive.extractall(out/n)
        sub=out/n/"submission"
        if k or s:prepare(sub,k,s)
        for case,src in [("tiny",out/"tiny.npy"),("320",VAL),("400",PUBLIC)]:
            a,_=run(sub,src,out/(n+case+".npy"))
            if n=="original":refs[case]=a
            if not np.array_equal(a,refs[case]):
                rejected[n]=dict(case=case,pixels=int((a!=refs[case]).sum()))
                break
        else:samples[n]=[]
    names=list(samples)
    for r in range(9):
        start=r%len(names)
        order=names[start:]+names[:start]
        if r%2:order=order[::-1]
        for n in order:
            a,t=run(out/n/"submission",PUBLIC,out/f"{n}-{r}.npy")
            assert np.array_equal(a,refs["400"])
            samples[n].append(t)
    means={n:statistics.mean(v) for n,v in samples.items()}
    report=dict(node=socket.gethostname(),samples=samples,means=means,rejected=rejected,selected=min(means,key=means.get))
    (out/"results.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=="__main__":
    main()
