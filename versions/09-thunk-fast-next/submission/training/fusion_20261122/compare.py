"""Adapt the measured upsample/concat fusion to packed MMAC and Early Exit."""
import os,sys,json,shutil,subprocess,zipfile,statistics,socket,hashlib,re
from pathlib import Path
import numpy as np
BASE=Path("outputs/slurm-1188325/final/verified-light/submission").resolve()
sys.path.insert(0,str(BASE/"training/mirror_stream"))
import speed
OUT=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"fusion"
OUT.mkdir(parents=True,exist_ok=True)
def replace(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)
def prepare(name,levels):
    dest=OUT/name/"submission"
    shutil.copytree(BASE,dest,ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(BASE.parent/"requirements.txt",dest.parent)
    if not levels:return dest
    p=dest/"csrc/conv_mmac.hip";s=p.read_text()
    s=s.replace("template<int Side, int Dilation>","template<int Side, int Dilation, bool Fused = false>")
    s=replace(s,"float* __restrict__ output, int ci, int co, bool relu) {","float* __restrict__ output, int ci, int co, bool relu, const float* skip, int ca, const int* ids) {")
    s=replace(s,"if (unsigned(iy) < Side && unsigned(ix) < Side)\n                v = input[((batch * ci + ic_base + ic) * Side + iy) * Side + ix];",
        """if (unsigned(iy) < Side && unsigned(ix) < Side) {
                if constexpr (Fused) {
                    const int source_batch = ids ? ids[batch] : batch;
                    const int channel = ic_base + ic;
                    if (channel < ca)
                        v = input[((source_batch * ca + channel) * (Side/2) + (iy/2)) * (Side/2) + ix/2];
                    else
                        v = skip[((source_batch * (ci-ca) + channel-ca) * Side + iy) * Side + ix];
                } else {
                    v = input[((batch * ci + ic_base + ic) * Side + iy) * Side + ix];
                }
            }""")
    s=replace(s,"float* output, int n, int ci, int co, bool relu) {","float* output, int n, int ci, int co, bool relu, const float* skip = nullptr, int ca = 0, const int* ids = nullptr) {")
    s=replace(s,"(kernel<Side, Dilation>)","(kernel<Side, Dilation, Fused>)")
    s=replace(s,"input, weights, bias, output, ci, co, relu);","input, weights, bias, output, ci, co, relu, skip, ca, ids);")
    p.write_text(s)
    p=dest/"csrc/unet_np.hip";s=p.read_text()
    anchor="int relu(float* x, int64_t total)"
    helper="""template<int Side>
int fused_block(const Weights* p,int layer,const float* low,const float* skip,float* tmp,float* out,
                int n,int ca,int cb,int co,const int* ids=nullptr) {
    int st=speed08_mmac::launch<Side,1,true>(low,p->w[layer],p->b[layer],tmp,n,ca+cb,kCO[layer],true,skip,ca,ids);
    if(st)return st;
    return conv(tmp,p->w[layer+1],p->b[layer+1],out,n,kCI[layer+1],Side,Side,co,3,1,1);
}
"""
    s=replace(s,anchor,helper+"\n"+anchor)
    specs={8:("c4","c3","cat3","c5",128,64,32,64),10:("c5","c2","cat2","c6",64,32,64,32),12:("c6","c1","cat1","c7",32,16,128,16)}
    for layer in levels:
        low,skip,cat,out,ca,cb,side,co=specs[layer]
        catline=f"    if ((st = upsample_concat({low}, {skip}, {cat}, n, {ca}, {cb}, {side//2}, {side//2})) != 0) goto done;"
        expected=2 if layer!=12 else 1
        assert s.count(catline)==expected
        s=s.replace(catline,"")
        old=f"block(p, {layer}, {cat}, tmp, {out}, n, {ca+cb}, {side}, {side}, {co})"
        new=f"fused_block<{side}>(p,{layer},{low},{skip},tmp,{out},n,{ca},{cb},{co})"
        assert s.count(old)==expected
        s=s.replace(old, "(tmp=arena+"+str(16 if layer==12 else 0)+"*plane, "+new+")")
        if layer==12:
            begin=s.index("            if(hard_ids){\n")
            end=s.index("            hipLaunchKernelGGL(fast_edges::head",begin)
            s=s[:begin]+"""            tmp=arena+16*plane;
            if((st=fused_block<128>(p,12,c6,c1,tmp,c7,hard,32,16,16,hard_ids))!=0)goto done;
"""+s[end:]
    p.write_text(s)
    r=subprocess.run(["bash",str(dest/"csrc/build.sh"),"gfx936"],capture_output=True,text=True)
    assert r.returncode==0,r.stderr[-4000:]
    return dest
names={"base":(),"dec3":(8,),"dec2":(10,),"dec1":(12,),"all":(8,10,12)}
paths={n:prepare(n,v) for n,v in names.items()}
refs={}
metrics={}
y=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
for n in names:
    metrics[n]={}
    for src,tag in [(speed.PUBLIC,"400"),(speed.VAL,"320")]:
        a,_=speed.run(paths[n],src,OUT/(n+tag+".npy"))
        if n=="base":refs[tag]=a
        assert np.array_equal(a,refs[tag]),(n,tag,int(np.count_nonzero(a!=refs[tag])))
        metrics[n]["sha"+tag]=speed.digest(a)
        if tag=="320":metrics[n]["dice"]=float(2*(a&y).sum()/(a.sum()+y.sum()))
    print("CHECK",n,metrics[n],flush=True)
times={n:[] for n in names}
order=list(names)
for r in range(12):
    rotated=order[r%len(order):]+order[:r%len(order)]
    for n in rotated if r%2==0 else rotated[::-1]:
        a,t=speed.run(paths[n],speed.PUBLIC,OUT/(n+"-time.npy"))
        assert speed.digest(a)==metrics[n]["sha400"]
        times[n].append(t)
for n,v in times.items():
    metrics[n].update(times=v,mean=statistics.mean(v),triples=[statistics.mean(v[i:i+3]) for i in (0,3,6,9)])
best=min(names,key=lambda n:metrics[n]["mean"])
# Validate arbitrary lengths and constant input before accepting a changed package.
for count in (1,17,103):
    data=np.random.default_rng(count).normal(size=(count,128,128)).astype("f4");data[0]=0
    src=OUT/("test"+str(count)+".npy");np.save(src,data)
    a,_=speed.run(paths["base"],src,OUT/"test-base.npy")
    b,_=speed.run(paths[best],src,OUT/"test-fused.npy")
    assert np.array_equal(a,b),(best,count)
gain=1-metrics[best]["mean"]/metrics["base"]["mean"]
report=dict(node=socket.gethostname(),metrics=metrics,best=best,gain=gain,base=str(BASE),source="experiments/fusion_20261122")
(OUT/"results.json").write_text(json.dumps(report,indent=2))
print("DONE",best,gain,{n:v["mean"] for n,v in metrics.items()},flush=True)
