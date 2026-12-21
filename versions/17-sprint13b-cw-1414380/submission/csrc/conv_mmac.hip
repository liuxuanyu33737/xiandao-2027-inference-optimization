// gfx936 3x3 cross-correlation. A rows are spatial positions; B rows are
// output channels. Each wave produces one block of 16x16 output values.
// The fixed U-Net spatial sizes, channel counts and dilation select the path.
#define HEAD_PARAMETERS_ONLY
#include "head_project.hip"
#undef HEAD_PARAMETERS_ONLY
namespace speed08_mmac {
using half4 = _Float16 __attribute__((ext_vector_type(4)));
using accum4 = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ accum4 multiply(half4 a, half4 b, accum4 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if __has_builtin(__builtin_amdgcn_mmac_f32_16x16x16f16)
    return __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);
#elif __has_builtin(__builtin_hcu_mmac_f32_16x16x16_f16)
    return __builtin_hcu_mmac_f32_16x16x16_f16(a, b, c);
#else
#error "The selected DTK compiler/architecture has no gfx936 FP16 MMAC builtin"
#endif
#else
    return c;
#endif
}

template<int Side, int Dilation, bool Fused = false>
__global__ __launch_bounds__(256) void kernel(const activation_t* __restrict__ input,
        const float* __restrict__ weights, const float* __restrict__ bias,
        activation_t* __restrict__ output, int ci, int co, bool relu, const activation_t* skip, int ca, const int* ids) {
    constexpr int width = Side >= 64 ? 64 : (Side < 32 ? 16 : 32);
    if constexpr (Fused){ci=Side==128?48:(Side==64?64:96); ca=Side==32?64:32; co=Side==128?16:32;ids=nullptr;}
    if constexpr (!Fused && Side==128){ci=16;co=16;}
    relu=true;
    constexpr int strips = width / 16;
    constexpr int input_w = width + 2 * Dilation;
    constexpr int input_h = 4 + 2 * Dilation;
    constexpr bool pack_lds = true;
    constexpr int entries = 16 * input_h * input_w;
    __shared__ half4 fragments[pack_lds ? entries / 4 : 1];
    __shared__ _Float16 pixels[pack_lds ? 1 : 16][input_h][input_w];
#ifndef SPEED08_MMAC_PACKED
    __shared__ half4 coeff[9][64];
#endif

    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = tid >> 6;
    const int row = lane & 15;
    const int quarter = lane >> 4;
    const int bx = (blockIdx.x % (Side / width)) * width;
    const int by = (blockIdx.x / (Side / width)) * 4;
    const int batch = blockIdx.z;
    constexpr bool pair=Side==32 || Side==64;const int oc_base = blockIdx.y * (pair?32:16);
    constexpr bool vec_out=Side>=32;
    constexpr bool vec_low=Side>32;
    const int b_lane=vec_out ? ((lane&48)|((row&3)<<2)|(row>>2)) : lane;
    const bool vec_read=Side>=32 || (Side==16 && ci==32);
    accum4 sums[strips], sums2[strips];
#pragma unroll
    for (int s = 0; s < strips; ++s) {
#pragma unroll
        for (int r = 0; r < 4; ++r){sums[s][r] = bias[oc_base + (vec_out?4*quarter+r:quarter+4*r)];if constexpr(pair)sums2[s][r]=bias[oc_base+16+(vec_out?4*quarter+r:quarter+4*r)];}
    }

    for (int ic_base = 0; ic_base < ci; ic_base += 16) {
        if (Fused && ic_base < ca) {
            constexpr int W2=width/2+2,H2=4, S2=Side/2;
            for(int j=tid;j<4*W2*H2;j+=256){
                const int y=by/2+(j/W2)%H2-1,x=bx/2+j%W2-1;
                half4 frag={};
                if(unsigned(x)<S2&&unsigned(y)<S2){
                    const int ch=ic_base+4*(j/(W2*H2));
                    const activation_t*src=input+(batch*ca+ch)*S2*S2+y*S2+x;
                    if constexpr(vec_low)frag=reinterpret_cast<const half4*>(input)[((batch*ca+ch)/4*S2+y)*S2+x];
                    else{
                        #pragma unroll
                        for(int r=0;r<4;r++)frag[r]=src[r*S2*S2];
                    }
                }
                fragments[j]=frag;
            }
        } else if constexpr (pack_lds) {
            for (int j = tid; j < entries / 4; j += 256) {
                const int group = j / (input_w * input_h);
                const int iy = by + (j / input_w) % input_h - Dilation;
                const int ix = bx + j % input_w - Dilation;
                half4 fragment = {};
                if (unsigned(iy) < Side && unsigned(ix) < Side) {
                    const int first_channel = ic_base + 4 * group;
                    const activation_t* first;
                    int channel_stride;
                    if constexpr (Fused) {
                        const int source_batch = ids ? ids[batch] : batch;
                        // Every configured input partition begins on a multiple of 16.
                        if (first_channel < ca) {
                            channel_stride = (Side / 2) * (Side / 2);
                            first = input + (source_batch * ca + first_channel) * channel_stride
                                + (iy / 2) * (Side / 2) + ix / 2;
                        } else {
                            channel_stride = Side * Side;
                            first = skip + (source_batch * (ci - ca) + first_channel - ca) * channel_stride
                                + iy * Side + ix;
                        }
                    } else {
                        channel_stride = Side * Side;
                        first = input + (batch * ci + first_channel) * channel_stride + iy * Side + ix;
                    }
                    if (vec_read) {
                        const activation_t* source=Fused?skip:input;
                        int planes=Fused?ci-ca:ci;
                        int channel=first_channel-(Fused?ca:0);
                        fragment=reinterpret_cast<const half4*>(source)[((batch*planes+channel)/4*Side+iy)*Side+ix];
                    } else {
                        #pragma unroll
                        for(int k=0;k<4;++k)fragment[k]=first[k*channel_stride];
                    }
                }
                fragments[j] = fragment;
            }
        } else {
        for (int j = tid; j < 16 * input_h * input_w; j += 256) {
            const int ic = j / (input_w * input_h);
            const int dy = j / input_w % input_h;
            const int dx = j % input_w;
            const int iy = by + dy - Dilation;
            const int ix = bx + dx - Dilation;
            float v = 0.f;
            if (unsigned(iy) < Side && unsigned(ix) < Side) {
                if constexpr (Fused) {
                    const int source_batch = ids ? ids[batch] : batch;
                    const int channel = ic_base + ic;
                    if (channel < ca)
                        v = input[((source_batch * ca + channel) * (Side/2) + (iy/2)) * (Side/2) + ix/2];
                    else
                        v = skip[((source_batch * (ci-ca) + channel-ca) * Side + iy) * Side + ix];
                } else {
                    v = input[((batch * ci + ic_base + ic) * Side + iy) * Side + ix];
                }
            }
            pixels[ic][dy][dx] = static_cast<_Float16>(v);
        }
        }
#ifndef SPEED08_MMAC_PACKED
        for (int j = tid; j < 9 * 64; j += 256) {
            const int tap = j >> 6;
            const int l = j & 63;
            const int oc = oc_base + (l & 15);
            const int first = ic_base + 4 * (l >> 4);
            half4 b;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                b[k] = static_cast<_Float16>(weights[(oc * ci + first + k) * 9 + tap]);
            coeff[tap][l] = b;
        }
#endif
        __syncthreads();
#pragma unroll
        for (int tap = 0; tap < 9; ++tap) {
            const int y = wave + (tap / 3) * Dilation;
#ifdef SPEED08_MMAC_PACKED
            const int tile = (oc_base/16) * (ci / 16) + ic_base / 16;
            const half4 b = reinterpret_cast<const half4*>(weights)[(tile * 9 + tap) * 64 + b_lane];
#else
            const half4 b = coeff[tap][lane];
#endif
#pragma unroll
            for (int s = 0; s < strips; ++s) {
                const int x = s * 16 + row + (tap % 3) * Dilation;
                half4 a;
                if constexpr (pack_lds) {
                    if(Fused && ic_base<ca)a=fragments[(quarter*4+(y+1)/2)*(width/2+2)+(x+1)/2];
                    else a = fragments[(quarter * input_h + y) * input_w + x];
                } else {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        a[k] = pixels[4 * quarter + k][y][x];
                }
                sums[s] = multiply(a, b, sums[s]);if constexpr(pair){const half4 b2=reinterpret_cast<const half4*>(weights)[((tile+ci/16)*9+tap)*64+b_lane];sums2[s]=multiply(a,b2,sums2[s]);}
            }
        }
        if (ic_base + 16 < ci) __syncthreads();
    }


    if constexpr(vec_out){
        if constexpr (!Fused && Side==128){
            if(ca==-1){
                half4 w;
                #pragma unroll
                for(int j=0;j<4;j++)w[j]=wh[row*16+4*quarter+j];
                #pragma unroll
                for(int s=0;s<strips;s++){
                    half4 a;
                    #pragma unroll
                    for(int j=0;j<4;j++)a[j]=fmaxf(sums[s][j],0.f);
                    accum4 acc={};
                    #pragma unroll
                    for(int j=0;j<4;j++)acc[j]=(quarter+4*j==9)?hb:0.f;
                    acc=multiply(a,w,acc);
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        int oc=quarter+4*j;
                        if(oc<10)output[((batch*10+oc)*128+by+wave)*128+bx+s*16+row]=acc[j];
                    }
                }
                return;
            }
        }
        #pragma unroll
        for(int u=0;u<(pair?2:1);u++){
            #pragma unroll
            for(int s=0;s<strips;s++){
                half4 v;
                #pragma unroll
                for(int r=0;r<4;r++)v[r]=fmaxf(u?sums2[s][r]:sums[s][r],0.f);
                int vec=(batch*co+oc_base+16*u)/4+quarter;
                reinterpret_cast<half4*>(output)[(vec*Side+by+wave)*Side+bx+s*16+row]=v;
            }
        }
        if constexpr(!Fused && (true || Side==128)){
            if(skip){
                auto* pooled=const_cast<activation_t*>(skip);
                __syncthreads();
                #pragma unroll
                for(int u=0;u<(pair?2:1);u++){
                    #pragma unroll
                    for(int s=0;s<strips;s++){
                        half4 v;
                        #pragma unroll
                        for(int r=0;r<4;r++){
                            float z=fmaxf(u?sums2[s][r]:sums[s][r],0.f);
                            v[r]=fmaxf(z,__shfl_xor(z,1,32));
                        }
                        if(!(row&1))fragments[(u*strips+s)*128+tid/2]=v;
                    }
                }
                __syncthreads();
                if constexpr (true){
                    constexpr int ww=width/2,groups=pair?8:4;
                    for(int j=tid;j<ww*groups*2;j+=256){
                        int col=j%ww,group=(j/ww)%groups,y=j/(groups*ww);
                        int pos=((group/4)*strips+col/8)*128+y*64+(group%4)*8+col%8;
                        half4 a=fragments[pos],b=fragments[pos+32],v;
                        #pragma unroll
                        for(int r=0;r<4;r++)v[r]=fmaxf(float(a[r]),float(b[r]));
                        int vec=(batch*co+oc_base)/4+group;
                        reinterpret_cast<half4*>(pooled)[(vec*(Side/2)+by/2+y)*(Side/2)+bx/2+col]=v;
                    }
                }else{
                    for(int j=tid;j<1024;j+=256){
                        int col=j%32,oc=(j/32)%16,y=j/512;
                        int pos=(col/8)*128 + y*64 + (oc/4)*8 + col%8;
                        half4 a=fragments[pos],b=fragments[pos+32];
                        pooled[((batch*16+oc)*64+by/2+y)*64+bx/2+col]=fmaxf(float(a[oc%4]),float(b[oc%4]));
                    }
                }
            }
        }
        return;
    }
    // Preserve the original rounding and channel order before the next MMAC.
    if constexpr (!Fused && Side==128) {
        if (ca==-1) {
            half4 w;
            #pragma unroll
            for(int j=0;j<4;j++)w[j]=wh[row*16+4*quarter+j];
            __syncthreads();
            #pragma unroll
            for(int s=0;s<strips;s++){
                half4 v;
                #pragma unroll
                for(int j=0;j<4;j++)v[j]=fmaxf(sums[s][j],0.f);
                fragments[s*256+tid]=v;
            }
            __syncthreads();
            #pragma unroll
            for(int s=0;s<strips;s++){
                half4 a;
                #pragma unroll
                for(int j=0;j<4;j++)a[j]=fragments[s*256+64*wave+16*j+row][quarter];
                accum4 acc={};
                #pragma unroll
                for(int j=0;j<4;j++)acc[j]=(quarter+4*j==9)?hb:0.f;
                acc=multiply(a,w,acc);
                #pragma unroll
                for(int j=0;j<4;j++){
                    int oc=quarter+4*j;
                    if(oc<10)output[((batch*10+oc)*128+by+wave)*128+bx+s*16+row]=acc[j];
                }
            }
            return;
        }
    }
#pragma unroll
    for (int s = 0; s < strips; ++s) {
        const int x = bx + s * 16 + row;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int oc = oc_base + quarter + 4 * r;
            const float v = sums[s][r];
            output[((batch * co + oc) * Side + by + wave) * Side + x] =
                relu ? fmaxf(v, 0.f) : v;if constexpr(pair){float v2=sums2[s][r];output[((batch*co+oc+16)*Side+by+wave)*Side+x]=relu?fmaxf(v2,0.f):v2;}
        }
    }
    if constexpr(!Fused && Side==128){
        if(skip){
            // The caller supplies a distinct writable buffer for pooled features.
            auto* pooled=const_cast<activation_t*>(skip);
            __syncthreads();  // Reuse LDS only after all MMAC input reads.
            #pragma unroll
            for(int s=0;s<strips;s++){
                half4 v;
                #pragma unroll
                for(int r=0;r<4;r++){
                    float z=fmaxf(sums[s][r],0.f);
                    v[r]=fmaxf(z,__shfl_xor(z,1,32));
                }
                if(!(row&1))fragments[s*128+tid/2]=v;
            }
            __syncthreads();
            for(int j=tid;j<1024;j+=256){
                int col=j%32,oc=(j/32)%16,y=j/512;
                int pos=(col/8)*128 + y*64 + (oc%4)*8 + col%8;
                half4 a=fragments[pos],b=fragments[pos+32];
                pooled[((batch*16+oc)*64+by/2+y)*64+bx/2+col]=fmaxf(float(a[oc/4]),float(b[oc/4]));
            }
        }
    }
}

template<int Side, int Dilation, bool Fused = false>
int launch(const activation_t* input, const float* weights, const float* bias,
           activation_t* output, int n, int ci, int co, bool relu, const activation_t* skip = nullptr, int ca = 0, const int* ids = nullptr) {
    constexpr int width = Side >= 64 ? 64 : (Side < 32 ? 16 : 32);
    const dim3 groups((Side / 4) * (Side / width), co / ((Side==32||Side==64)?32:16), n);
    hipLaunchKernelGGL((kernel<Side, Dilation, Fused>), groups, dim3(256), 0, 0,
                       input, weights, bias, output, ci, co, relu, skip, ca, ids);
    return static_cast<int>(hipGetLastError());
}
} // namespace speed08_mmac
