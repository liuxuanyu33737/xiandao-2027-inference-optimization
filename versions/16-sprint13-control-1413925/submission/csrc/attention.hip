// One 16-dimensional head on the 16 x 16 bottleneck map, with learned projections.
namespace fault_attention {
#include "attention_weights.inc"
constexpr int N=256, D=16;
__global__ void project_qkv(const activation_t* x,float* qkv){
    constexpr int M=8;
    int first=blockIdx.x*M,t=threadIdx.x,b=blockIdx.y;float a[M]={};
    #pragma unroll 4
    for(int j=0;j<64;j++){
     float u=x[(b*64+j)*256+t];
     #pragma unroll
     for(int r=0;r<M;r++)a[r]=fmaf(u,qkv_w[(first+r)*64+j],a[r]);
    }
    #pragma unroll
    for(int r=0;r<M;r++)qkv[(b*48+first+r)*256+t]= a[r];
   }
__global__ void add_projection(activation_t* x,const float* context){
    constexpr int M=8;
    int first=blockIdx.x*M,t=threadIdx.x,b=blockIdx.y;float a[M]={};
    #pragma unroll 4
    for(int j=0;j<16;j++){
     float u=context[(b*16+j)*256+t];
     #pragma unroll
     for(int r=0;r<M;r++)a[r]=fmaf(u,out_w[(first+r)*16+j],a[r]);
    }
    #pragma unroll
    for(int r=0;r<M;r++)x[(b*64+first+r)*256+t]+= a[r];
   }
__global__ void scores(const float* qkv,float* matrix){
    int key=threadIdx.x,query=blockIdx.x,b=blockIdx.y;
    const float* q=qkv+b*48*N;
    const float* k=q+D*N;
    float z=0.f;
    #pragma unroll
    for(int d=0;d<D;++d)z=fmaf(q[d*N+query],k[d*N+key],z);
    matrix[(b*N+query)*N+key]=z*.25f;
}
__global__ void normalize(float* matrix){
    __shared__ float reduce[N];
    int k=threadIdx.x;
    float* row=matrix+(blockIdx.y*N+blockIdx.x)*N;
    float z=row[k];
    reduce[k]=z;__syncthreads();
    for(int step=N/2;step;step/=2){
        if(k<step)reduce[k]=fmaxf(reduce[k],reduce[k+step]);
        __syncthreads();
    }
    float p=expf(z-reduce[0]);
    __syncthreads();
    reduce[k]=p;__syncthreads();
    for(int step=N/2;step;step/=2){
        if(k<step)reduce[k]+=reduce[k+step];
        __syncthreads();
    }
    row[k]=p/reduce[0];
}
__global__ void weighted(const float* qkv,const float* matrix,float* context){
    int key=threadIdx.x%32,query=blockIdx.x*8+threadIdx.x/32,b=blockIdx.y;
    const float* row=matrix+(b*N+query)*N;
    const float* v=qkv+(b*48+2*D)*N;
    #pragma unroll
    for(int d=0;d<D;++d){
        float val=0.f;
        #pragma unroll
        for(int j=key;j<N;j+=32)val=fmaf(row[j],v[d*N+j],val);
        for(int off=16;off;off/=2)val+=__shfl_xor(val,off,32);
        if(key==0)context[(b*D+d)*N+query]=val;
    }
}
// Eight queries share one 32-key K/V tile. Retain the scaled running sum,
// maximum and denominator between tiles without storing a global N x N matrix.
__global__ void streaming(const float* qkv,float* context){
    constexpr int M=2;
    __shared__ float keys[16][32],values[32][17],probs[M][8][32];
    int tid=threadIdx.x,lane=tid%32,row=tid/32,b=blockIdx.y;
    const float* q=qkv+b*48*N;const float* k=q+D*N;const float* v=k+D*N;
    int query=blockIdx.x*8*M+row;
    float mx[M],den[M]={},acc[M]={},rs[M];
    #pragma unroll
    for(int u=0;u<M;u++)mx[u]=-INFINITY;
    for(int start=0;start<N;start+=32){
        #pragma unroll
        for(int i=tid;i<D*32;i+=256){
            int d=i/32,j=i%32;
            keys[d][j]=k[d*N+start+j];
            values[j][d]=v[d*N+start+j];
        }
        __syncthreads();
        #pragma unroll
        for(int u=0;u<M;u++){
            float z=0;
            #pragma unroll
            for(int d=0;d<D;d++)z=fmaf(q[d*N+query+u*8],keys[d][lane],z);
            z*=.25f;float top=z;
            #pragma unroll
            for(int off=16;off;off/=2)top=fmaxf(top,__shfl_xor(top,off,32));
            top=fmaxf(top,mx[u]);rs[u]=expf(mx[u]-top);
            float prob=expf(z-top);probs[u][row][lane]=prob;
            float sum=prob;
            #pragma unroll
            for(int off=16;off;off/=2)sum+=__shfl_xor(sum,off,32);
            den[u]=den[u]*rs[u]+sum;mx[u]=top;
        }
        __syncthreads();
        if(lane<D){
            #pragma unroll
            for(int u=0;u<M;u++)acc[u]*=rs[u];
            #pragma unroll
            for(int j=0;j<32;j++){
                float val=values[j][lane];
                #pragma unroll
                for(int u=0;u<M;u++)acc[u]=fmaf(probs[u][row][j],val,acc[u]);
            }
        }
        __syncthreads();
    }
    if(lane<D)for(int u=0;u<M;u++)context[(b*D+lane)*N+query+8*u]=acc[u]/den[u];
}
int apply(activation_t* x,float* scratch,int b){
    float* qkv=scratch;
    float* context=qkv+b*48*N;
    hipLaunchKernelGGL(project_qkv,dim3(48,b),dim3(N),0,0,x,qkv);
    if(hipGetLastError()!=hipSuccess)return 31;
#ifdef FAULT_STREAMING
    hipLaunchKernelGGL(streaming,dim3(N/16,b),dim3(256),0,0,qkv,context);
#else
    float* matrix=context+b*D*N;
    hipLaunchKernelGGL(scores,dim3(N,b),dim3(N),0,0,qkv,matrix);
    if(hipGetLastError()!=hipSuccess)return 32;
    hipLaunchKernelGGL(normalize,dim3(N,b),dim3(N),0,0,matrix);
    if(hipGetLastError()!=hipSuccess)return 33;
    hipLaunchKernelGGL(weighted,dim3(N/8,b),dim3(256),0,0,qkv,matrix,context);
#endif
    if(hipGetLastError()!=hipSuccess)return 34;
    hipLaunchKernelGGL(add_projection,dim3(64,b),dim3(N),0,0,x,context);
    return static_cast<int>(hipGetLastError());
}
}
// Diagnostic entry accepts device pointers only; the submitted main uses run_inference.
extern "C" int fault_attention_device(activation_t* x,float* scratch,int n){
    return fault_attention::apply(x,scratch,n);
}
