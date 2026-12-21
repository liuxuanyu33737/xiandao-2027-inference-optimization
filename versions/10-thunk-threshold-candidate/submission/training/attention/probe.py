import importlib.util,json,os,socket,time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend
out=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"probe"
out.mkdir(parents=True)
rows={}
package=importlib.util.find_spec("flash_attn") is not None
print("torch",torch.__version__,"flash_attn installed",package,flush=True)
for d in (16,32,64):
    torch.manual_seed(7289)
    q,k,v=[torch.randn(16,1,256,d,device="cuda",dtype=torch.float16) for i in range(3)]
    with sdpa_kernel(SDPBackend.MATH):
        reference=F.scaled_dot_product_attention(q,k,v)
    implementations={"forced_flash":SDPBackend.FLASH_ATTENTION,"math":SDPBackend.MATH}
    def run(name,backend):
        if name=="upstream":
            from flash_attn import flash_attn_func
            return flash_attn_func(q.transpose(1,2).contiguous(),k.transpose(1,2).contiguous(),v.transpose(1,2).contiguous()).transpose(1,2)
        with sdpa_kernel(backend):return F.scaled_dot_product_attention(q,k,v)
    if package:implementations["upstream"]=None
    for name,backend in implementations.items():
        try:
            y=run(name,backend)
            torch.cuda.synchronize()
            err=(y-reference).abs().max().item()
            torch.testing.assert_close(y,reference,atol=.006,rtol=.02)
            start=time.perf_counter()
            for _ in range(20):run(name,backend)
            torch.cuda.synchronize()
            rows[f"{name}-{d}"]=dict(ok=True,max_error=err,ms=(time.perf_counter()-start)*50)
        except Exception as exc:rows[f"{name}-{d}"]=dict(ok=False,error=repr(exc))
report=dict(node=socket.gethostname(),gpu=str(torch.cuda.get_device_properties(0)),torch=torch.__version__,upstream_installed=package,results=rows)
(out/"results.json").write_text(json.dumps(report,indent=2))
print(report,flush=True)
