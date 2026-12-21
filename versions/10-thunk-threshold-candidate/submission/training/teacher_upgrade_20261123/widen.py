"""Function-preserving 32-to-48 BN U-Net channel expansion (Net2Wider style)."""
import sys,importlib.util
from pathlib import Path
import torch
spec=importlib.util.spec_from_file_location("widen_recipe",Path("experiments/tricks_20261121/run.py").resolve())
recipe=importlib.util.module_from_spec(spec);spec.loader.exec_module(recipe)
@torch.no_grad()
def widen_teacher(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    old=recipe.Net(True,2,True,32).cuda().eval()
    old.load_state_dict(torch.load("outputs/slurm-1185161/tricks2/width32/best.pt",map_location="cpu",weights_only=False)["unfolded"])
    new=recipe.Net(True,2,True,48).cuda().eval()
    names=("enc1","enc2","enc3","bridge","dec3","dec2","dec1")
    sizes=dict(enc1=32,enc2=64,enc3=128,bridge=256,dec3=128,dec2=64,dec1=32)
    rng=torch.Generator(device="cuda").manual_seed(seed+23)
    maps={name:torch.cat((torch.arange(c,device="cuda"),torch.randint(c,(c//2,),device="cuda",generator=rng))) for name,c in sizes.items()}
    inputs=dict(enc1=torch.zeros(1,device="cuda",dtype=torch.long),enc2=maps["enc1"],enc3=maps["enc2"],bridge=maps["enc3"],dec3=torch.cat((maps["bridge"],maps["enc3"]+256)),dec2=torch.cat((maps["dec3"],maps["enc2"]+128)),dec1=torch.cat((maps["dec2"],maps["enc1"]+64)))
    def conv(a,b,im,om):
        partition=.8+.4*torch.rand(b.weight.shape,device="cuda",generator=rng)
        total=torch.zeros((b.out_channels,a.in_channels,*a.kernel_size),device="cuda")
        total.index_add_(1,im,partition)
        b.weight.copy_(a.weight.index_select(0,om).index_select(1,im)*partition/total.index_select(1,im))
        b.bias.copy_(a.bias[om])
    def bn(a,b,om):
        for key in ("weight","bias","running_mean","running_var"):getattr(b,key).copy_(getattr(a,key)[om])
        b.num_batches_tracked.copy_(a.num_batches_tracked)
    for name in names:
        a,b=getattr(old,name),getattr(new,name);om=maps[name]
        conv(a[0],b[0],inputs[name],om);bn(a[1],b[1],om)
        conv(a[3],b[3],om,om);bn(a[4],b[4],om)
    one=torch.zeros(1,device="cuda",dtype=torch.long)
    conv(old.head,new.head,maps["dec1"],one)
    conv(old.aux3,new.aux3,maps["dec3"],one);conv(old.aux2,new.aux2,maps["dec2"],one)
    # Test actual source-network equivalence before any optimization.
    sample=torch.randn(2,1,128,128,device="cuda",generator=rng)
    expected=old(sample);actual=new(sample)
    torch.testing.assert_close(expected,actual,atol=.002,rtol=.0003)
    print("WIDEN_EQUIVALENCE_MAX_ABS",float((expected-actual).abs().max()),flush=True)
    del old
    return new
