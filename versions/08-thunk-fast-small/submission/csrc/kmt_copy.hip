#include <hip/hip_runtime.h>
extern "C" __global__ void copy16(const uint4*src,uint4*dst,unsigned n){
 unsigned i=blockIdx.x*256+threadIdx.x;
 for(;i<n;i+=65536)dst[i]=src[i];
}
extern "C" __global__ void normalize128(float*data,unsigned*bad){
 __shared__ double scratch[256];unsigned t=threadIdx.x;float*image=data+blockIdx.x*16384;
 double sum=0;for(unsigned i=t;i<16384;i+=256){float v=image[i];if((__float_as_uint(v)&0x7f800000u)==0x7f800000u)atomicExch(bad,1u);sum+=double(v);}
 scratch[t]=sum;__syncthreads();for(unsigned k=128;k;k>>=1){if(t<k)scratch[t]+=scratch[t+k];__syncthreads();}double mean=scratch[0]/16384.0;__syncthreads();
 double sq=0;for(unsigned i=t;i<16384;i+=256){double d=double(image[i])-mean;sq+=d*d;}
 scratch[t]=sq;__syncthreads();for(unsigned k=128;k;k>>=1){if(t<k)scratch[t]+=scratch[t+k];__syncthreads();}double sd=sqrt(scratch[0]/16384.0);__syncthreads();
 for(unsigned i=t;i<16384;i+=256)image[i]=sd==0?0:float((double(image[i])-mean)/sd);
}
