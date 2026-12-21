#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stddef.h>
using activation_t = _Float16;
#define SPEED08_MMAC_PACKED
#include "conv_mmac.hip"
#include "fast_edges.hip"
#include "attention.hip"
template<int S> __device__ __forceinline__ void pool_fixed(const activation_t*in,activation_t*out,int total){
 constexpr int OW=S/2,AREA=OW*OW;
 for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<(unsigned)total;i+=gridDim.x*blockDim.x){
  unsigned pos=i&(AREA-1),plane=i/AREA,base=plane*S*S+(pos/OW*2)*S+(pos%OW)*2;
  float a=in[base],b=in[base+1],c=in[base+S],d=in[base+S+1];out[i]=fmaxf(fmaxf(a,b),fmaxf(c,d));
 }
}
__global__ void maxpool2_kernel(const activation_t*in,activation_t*out,int64_t n,int64_t c,int64_t h,int64_t w){
 if(h==128)pool_fixed<128>(in,out,int(n*c*4096));
 else if(h==64)pool_fixed<64>(in,out,int(n*c*1024));
 else if(h==32)pool_fixed<32>(in,out,int(n*c*256));
}
template __global__ void speed08_mmac::kernel<16,2,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<32,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<64,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<128,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<32,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<64,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<128,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
