namespace early_exit {
#include "exit_weights.inc"
// A separate diagnostic process can inspect the actual batch counts.
static thread_local int64_t early_images=0, late_images=0;
__global__ void channel_score(const float* low,float* scores){
    const int channel=blockIdx.x,image=blockIdx.y,t=threadIdx.x;
    const float* values=low+(image*32+channel)*4096;
    float sum=0.f,sq=0.f;
    for(int i=t;i<4096;i+=256){float z=values[i];sum+=z;sq+=z*z;}
    __shared__ float accum[256];
    accum[t]=(sum*gate_w[channel]+sq*gate_w[32+channel])/4096.f;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d)accum[t]+=accum[t+d];
        __syncthreads();
    }
    if(!t)scores[image*32+channel]=accum[0];
}
__global__ void partition_images(const float* scores,int* layout,int n,float cutoff){
    __shared__ int is_late[128];
    int i=threadIdx.x;
    if(i<n){
        float s=gate_b[0];
        #pragma unroll
        for(int j=0;j<32;++j)s+=scores[i*32+j];
        is_late[i]=(s<cutoff);
    }
    __syncthreads();
    if(!i){
        int pos=0;
        for(int j=0;j<n;++j)if(is_late[j])layout[1+pos++]=j;
        layout[0]=pos;
        for(int j=0;j<n;++j)if(!is_late[j])layout[1+pos++]=j;
    }
}
__global__ void early_mask(const float* high,const float* low,uint8_t* out,
                           const int* ids,float threshold){
    const int b=ids?ids[blockIdx.y]:int(blockIdx.y);
    const int pos=blockIdx.x*256+threadIdx.x;
    const int y=pos/64,x=pos%64;
    float z[4]={low_bias[0],low_bias[1],low_bias[2],low_bias[3]};
    const bool inside=x>0 && x<63 && y>0 && y<63;
    for(int c=0;c<32;++c){
        const float* plane=low+(b*32+c)*4096;
        #pragma unroll
        for(int dy=-1;dy<=1;++dy){
            #pragma unroll
            for(int dx=-1;dx<=1;++dx){
                float v=(inside || (unsigned(y+dy)<64 && unsigned(x+dx)<64))?plane[pos+dy*64+dx]:0.f;
                #pragma unroll
                for(int ph=0;ph<4;++ph)z[ph]+=v*low_w[(ph*32+c)*9+(dy+1)*3+dx+1];
            }
        }
    }
    #pragma unroll
    for(int ph=0;ph<4;++ph){
        const int i=(2*y+ph/2)*128+2*x+ph%2;
        #pragma unroll
        for(int c=0;c<16;++c)z[ph]+=high[(b*16+c)*16384+i]*high_w[ph*16+c];
        out[b*16384+i]=z[ph]>threshold;
    }
}
__global__ void compact_upcat(const float* low,const float* high,float* cat,
                                const int* ids,int total){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=gridDim.x*blockDim.x){
        const int compact=i/(48*16384),pos=i%16384,c=(i/16384)%48,b=ids[compact];
        cat[i]=(c<32)?low[(b*32+c)*4096+(pos/128/2)*64+(pos%128)/2]
                      :high[(b*16+c-32)*16384+pos];
    }
}
}
extern "C" void exit_diagnostics(int64_t* value){
    value[0]=early_exit::early_images;value[1]=early_exit::late_images;
}
