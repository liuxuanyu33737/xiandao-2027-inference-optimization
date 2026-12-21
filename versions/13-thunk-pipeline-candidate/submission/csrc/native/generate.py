import os
from pathlib import Path
import re,json,subprocess
H=Path(__file__).resolve().parent
s=(H/"metadata.txt").read_text();ks=[]
for c in re.split(r'^  - \.args:\s*$',s,flags=re.M)[1:]:
 k={a:b.strip().strip("'\"") for a,b in re.findall(r'^    (\.[\w_]+):\s*(.+)$',c,re.M)}
 args=[]
 for a in re.split(r'^      - ',c.split('    .fp64_status:')[0],flags=re.M)[1:]:
  args.append({x:y.strip() for x,y in re.findall(r'(\.[\w_]+):\s*([^\n]+)',a)})
 k[".args"]=args;ks.append(k)
names=["fast_edges::first(","fast_edges::head(","maxpool2_kernel(","fault_attention::project_qkv(","fault_attention::add_projection(","fault_attention::streaming(",
"speed08_mmac::kernel<16, 2, false>","speed08_mmac::kernel<32, 1, false>","speed08_mmac::kernel<64, 1, false>","speed08_mmac::kernel<128, 1, false>",
"speed08_mmac::kernel<32, 1, true>","speed08_mmac::kernel<64, 1, true>","speed08_mmac::kernel<128, 1, true>"]
for k in ks:k["demangled"]=subprocess.check_output([os.environ["DTKROOT"]+"/llvm/bin/llvm-cxxfilt",k[".name"]],text=True).strip()
selected=[]
for n in names:
 a=[k for k in ks if n in k["demangled"]];assert len(a)==1,(n,a);selected+=a
expected=[
[(0,8),(8,8),(16,8),(24,8)],
[(0,8),(8,8),(16,8),(24,8),(32,4),(36,4),(40,8)],
[(0,8),(8,8),(16,8),(24,8),(32,8),(40,8)],
[(0,8),(8,8)],[(0,8),(8,8)],[(0,8),(8,8)]]+[
[(0,8),(8,8),(16,8),(24,8),(32,4),(36,4),(40,1),(48,8),(56,4),(64,8)]]*7
for k,e in zip(selected,expected):
 actual=[(int(a[".offset"],0),int(a[".size"],0)) for a in k[".args"]]
 assert actual==e,(k[".name"],actual,e)

(H/"manifest.json").write_text(json.dumps(selected,indent=2))
header="static const char* kSymbols[]={\n"+",\n".join(json.dumps(k[".symbol"]) for k in selected)+"\n};\n"
header+="static const unsigned kArgSizes[]={"+",".join(k[".kernarg_segment_size"] for k in selected)+"};\n"
(H/"manifest.inc").write_text(header)
