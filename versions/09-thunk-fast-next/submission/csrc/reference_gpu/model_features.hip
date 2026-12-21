#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stddef.h>
using activation_t = float;
#define SPEED08_MMAC_PACKED
#include "conv_mmac.hip"
#include "fast_edges.hip"
#include "attention.hip"
__global__ void maxpool2_kernel(const activation_t*in,activation_t*out,int64_t n,int64_t c,int64_t h,int64_t w){
 int64_t oh=h/2,ow=w/2,total=n*c*oh*ow;
 for(int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=(int64_t)gridDim.x*blockDim.x){
  int64_t x=i%ow,y=(i/ow)%oh,cc=(i/(ow*oh))%c,b=i/(ow*oh*c),base=((b*c+cc)*h+y*2)*w+x*2;
  float a=in[base],b0=in[base+1],d=in[base+w],e=in[base+w+1];out[i]=fmaxf(fmaxf(a,b0),fmaxf(d,e));
 }
}
template __global__ void speed08_mmac::kernel<16,2,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<32,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<64,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<128,1,false>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<32,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<64,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
template __global__ void speed08_mmac::kernel<128,1,true>(const activation_t*,const float*,const float*,activation_t*,int,int,bool,const activation_t*,int,const int*);
