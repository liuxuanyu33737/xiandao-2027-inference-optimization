// Offline fixed dilation=2 bridge; zero padding=2, FP16 products/FP32 sum.
namespace {

__global__ __launch_bounds__(256) void conv2d_fp16_dilated_kernel(
        const float* __restrict__ input, const float* __restrict__ weight,
        const float* __restrict__ bias, float* __restrict__ output,
        int64_t ci, int64_t h, int64_t w, int64_t co, int relu) {
    __shared__ __half s_in[IC_TILE][TILE_H + 4][TILE_W + 4];
    __shared__ __half s_w[OC_TILE][IC_TILE][9];

    const int tid = threadIdx.x;
    const int tx = tid % TILE_W;
    const int ty = tid / TILE_W;
    const int tiles_x = static_cast<int>((w + TILE_W - 1) / TILE_W);
    const int tile = static_cast<int>(blockIdx.x);
    const int ty0 = (tile / tiles_x) * TILE_H;
    const int tx0 = (tile % tiles_x) * TILE_W;
    const int oc0 = static_cast<int>(blockIdx.y) * OC_TILE;
    const int batch = static_cast<int>(blockIdx.z);
    const int oy = ty0 + ty;
    const int ox = tx0 + tx;
    float acc[OC_TILE];
#pragma unroll
    for (int o = 0; o < OC_TILE; ++o) {
        acc[o] = (oc0 + o < co && bias) ? bias[oc0 + o] : 0.0f;
    }

    const int in_elems = IC_TILE * (TILE_H + 4) * (TILE_W + 4);
    for (int ic0 = 0; ic0 < ci; ic0 += IC_TILE) {
        const int ic_count = static_cast<int>(ci - ic0 < IC_TILE ? ci - ic0 : IC_TILE);

        for (int idx = tid; idx < in_elems; idx += blockDim.x) {
            const int xx = idx % (TILE_W + 4);
            const int yy = (idx / (TILE_W + 4)) % (TILE_H + 4);
            const int ic = idx / ((TILE_W + 4) * (TILE_H + 4));
            const int iy = ty0 + yy - 2;
            const int ix = tx0 + xx - 2;
            float v = 0.0f;
            if (ic < ic_count && iy >= 0 && iy < h && ix >= 0 && ix < w) {
                v = input[((batch * ci + ic0 + ic) * h + iy) * w + ix];
            }
            s_in[ic][yy][xx] = __float2half(v);
        }

        const int w_elems = OC_TILE * IC_TILE * 9;
        for (int idx = tid; idx < w_elems; idx += blockDim.x) {
            const int k = idx % 9;
            const int ic = (idx / 9) % IC_TILE;
            const int o = idx / (9 * IC_TILE);
            const int oc = oc0 + o;
            float v = 0.0f;
            if (o < OC_TILE && oc < co && ic < ic_count) {
                v = weight[((oc * ci + ic0 + ic) * 3 + (k / 3)) * 3 + (k % 3)];
            }
            s_w[o][ic][k] = __float2half(v);
        }
        __syncthreads();

        if (oy < h && ox < w) {
#pragma unroll
            for (int ic = 0; ic < IC_TILE; ic += 2) {
                if (ic >= ic_count) break;
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const __half* row0 = &s_in[ic][ty + 2 * ky][tx];
                    const __half* row1 = &s_in[ic + 1][ty + 2 * ky][tx];
#pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const __half2 a = __halves2half2(row0[2 * kx], row1[2 * kx]);
#pragma unroll
                        for (int o = 0; o < OC_TILE; ++o) {
                            const __half2 wv = __halves2half2(
                                s_w[o][ic][ky * 3 + kx],
                                s_w[o][ic + 1][ky * 3 + kx]);
                            acc[o] = __builtin_amdgcn_fdot2(a, wv, acc[o], false);
                        }
                    }
                }
            }
        }
        if (ic0 + IC_TILE >= ci) break;
        __syncthreads();
    }

    if (oy < h && ox < w) {
#pragma unroll
        for (int o = 0; o < OC_TILE; ++o) {
            if (oc0 + o < co) {
                float v = acc[o];
                if (relu && v < 0.0f) v = 0.0f;
                output[((batch * co + oc0 + o) * h + oy) * w + ox] = v;
            }
        }
    }
}
}  // namespace


int launch_conv2d_hip_fp16_dilated(const float* input, const float* weight,
    const float* bias, float* output, int64_t n, int64_t ci, int64_t h,
    int64_t w, int64_t co, int relu) {
    const dim3 grid(((w+TILE_W-1)/TILE_W)*((h+TILE_H-1)/TILE_H),co/OC_TILE,n);
    hipLaunchKernelGGL(conv2d_fp16_dilated_kernel,grid,dim3(256),0,0,
                      input,weight,bias,output,ci,h,w,co,relu);
    return static_cast<int>(hipGetLastError());
}
