__global__ void tile_head(const float* __restrict__ in,const float* __restrict__ weights,
                          const float* __restrict__ bias,uint8_t* __restrict__ out,float threshold) {
    constexpr int width=32,height=8,stride=34,tileSize=340;
    __shared__ float tile[16*tileSize];
    const int t=threadIdx.x,b=blockIdx.y;
    const int x0=(blockIdx.x%4)*width,y0=(blockIdx.x/4)*height;
    for(int k=t;k<16*tileSize;k+=256) {
        const int c=k/tileSize,offset=k%tileSize;
        const int x=x0+offset%stride-1,y=y0+offset/stride-1;
        tile[k]=(unsigned(x)<128 && unsigned(y)<128)?in[(b*16+c)*16384+y*128+x]:0.f;
    }
    __syncthreads();
    const int x=t%width,y=t/width,local=y*stride+x;
    float z=bias[0],d=local_b[0];
    #pragma unroll
    for(int c=0;c<16;++c) {
        const float* v=tile+c*tileSize+local;
        z+=v[stride+1]*weights[c];
        #pragma unroll
        for(int ky=0;ky<3;++ky){
            #pragma unroll
            for(int kx=0;kx<3;++kx)d+=v[ky*stride+kx]*local_w[c*9+ky*3+kx];
        }
    }
    out[b*16384+(y0+y)*128+x0+x]=(z+d)>threshold;
}
