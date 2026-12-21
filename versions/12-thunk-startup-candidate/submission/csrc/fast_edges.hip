namespace fast_edges {
template<int C0,int C1,int S>
__global__ void upcat(const float *__restrict__ low,const float *__restrict__ skip,
                      float *__restrict__ out,int total) {
    constexpr int side=2*S, pixels=side*side;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=gridDim.x*blockDim.x){
        int plane=i/pixels, pos=i%pixels, b=plane/(C0+C1), c=plane%(C0+C1);
        if(c<C0) out[i]=low[(b*C0+c)*S*S+(pos/side/2)*S+(pos%side)/2];
        else out[i]=skip[(b*C1+c-C0)*pixels+pos];
    }
}

__global__ void first(const float *__restrict__ in,const float *__restrict__ weights,
                      const float *__restrict__ bias,activation_t *__restrict__ out){
    // A tile produces four channels. Adjacent threads write adjacent pixels.
    constexpr int width=32,height=8,halo=width+2;
    __shared__ __half tile[(height+2)*halo];
    const int t=threadIdx.x,tx=t%width,ty=t/width;
    const int sx=(blockIdx.x%4)*width,sy=(blockIdx.x/4)*height;
    const int b=blockIdx.z,first_channel=blockIdx.y*4;
    for(int k=t;k<(height+2)*halo;k+=256){
        int x=sx+k%halo-1,y=sy+k/halo-1;
        tile[k]=__float2half((unsigned(x)<128 && unsigned(y)<128)?in[b*16384+y*128+x]:0.f);
    }
    __syncthreads();
    float a[4];
    #pragma unroll
    for(int c=0;c<4;++c)a[c]=bias[first_channel+c];
    #pragma unroll
    for(int ky=0;ky<3;++ky){
        #pragma unroll
        for(int kx=0;kx<3;++kx){
            const auto value=__halves2half2(tile[(ty+ky)*halo+tx+kx],__float2half(0.f));
            #pragma unroll
            for(int c=0;c<4;++c){
                const auto weight=__halves2half2(__float2half(weights[(first_channel+c)*9+ky*3+kx]),__float2half(0.f));
                a[c]=__builtin_amdgcn_fdot2(value,weight,a[c],false);
            }
        }
    }
    #pragma unroll
    for(int c=0;c<4;++c)out[((b*16+first_channel+c)*128+sy+ty)*128+sx+tx]=fmaxf(a[c],0.f);
}

#include "readout_values.hip"
__global__ void head(const activation_t *__restrict__ in,const float *__restrict__ weights,
                     const float *__restrict__ bias,uint8_t *__restrict__ out,
                     int count,float threshold,const int* ids=nullptr){
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x){
        int b=i/16384,pos=i%16384;
        float z=bias[0];
        #pragma unroll
        for(int c=0;c<16;++c)z+=in[(b*16+c)*16384+pos]*weights[c];
        const int x=pos%128,y=pos/128;
        float d=local_b[0];
        const bool interior=x>0 && x<127 && y>0 && y<127;
        #pragma unroll
        for(int c=0;c<16;++c){
            const activation_t* plane=in+(b*16+c)*16384;
            #pragma unroll
            for(int ky=-1;ky<=1;++ky){
                #pragma unroll
                for(int kx=-1;kx<=1;++kx){
                    if(interior || (unsigned(y+ky)<128 && unsigned(x+kx)<128))
                        d+=plane[pos+ky*128+kx]*local_w[c*9+(ky+1)*3+(kx+1)];
                }
            }
        }
        out[(ids?ids[b]:b)*16384+pos]=(z+d)>threshold;
    }
}
}
