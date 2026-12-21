// FP16-input / FP32-accumulate version of the 8x32 tiled 3x3 convolution.
// Included after conv2d.hip so the FP32 fallback is available.
#include "conv2d.hip"
#include <hip/hip_fp16.h>

namespace {

__global__ __launch_bounds__(256) void conv2d_fp16_kernel(
        const float* __restrict__ input, const float* __restrict__ weight,
        const float* __restrict__ bias, float* __restrict__ output,
        int64_t ci, int64_t h, int64_t w, int64_t co, int relu) {
    __shared__ __half s_in[IC_TILE][TILE_H + 2][TILE_W + 2];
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

    const int in_elems = IC_TILE * (TILE_H + 2) * (TILE_W + 2);
    for (int ic0 = 0; ic0 < ci; ic0 += IC_TILE) {
        const int ic_count = static_cast<int>(ci - ic0 < IC_TILE ? ci - ic0 : IC_TILE);

        for (int idx = tid; idx < in_elems; idx += blockDim.x) {
            const int xx = idx % (TILE_W + 2);
            const int yy = (idx / (TILE_W + 2)) % (TILE_H + 2);
            const int ic = idx / ((TILE_W + 2) * (TILE_H + 2));
            const int iy = ty0 + yy - 1;
            const int ix = tx0 + xx - 1;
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
                    const __half* row0 = &s_in[ic][ty + ky][tx];
                    const __half* row1 = &s_in[ic + 1][ty + ky][tx];
#pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const __half2 a = __halves2half2(row0[kx], row1[kx]);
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

int launch_conv2d_hip_fp16(const float* input, const float* weight, const float* bias,
                           float* output, int64_t ci, int64_t h, int64_t w,
                           int64_t co, int64_t kh, int64_t kw, int64_t ph, int64_t pw,
                           int64_t total, uintptr_t stream, int relu = 0) {
    if (kh == 3 && kw == 3 && ph == 1 && pw == 1 && co % OC_TILE == 0 && ci > 0) {
        const int tiles_x = static_cast<int>((w + TILE_W - 1) / TILE_W);
        const int tiles_y = static_cast<int>((h + TILE_H - 1) / TILE_H);
        const dim3 grid(tiles_x * tiles_y, static_cast<unsigned>(co / OC_TILE),
                        static_cast<unsigned>(total / (co * h * w)));
        hipLaunchKernelGGL(conv2d_fp16_kernel, grid, dim3(256), 0,
                           reinterpret_cast<hipStream_t>(stream), input, weight, bias,
                           output, ci, h, w, co, relu);
        return static_cast<int>(hipGetLastError());
    }
    return launch_conv2d_hip(input, weight, bias, output, ci, h, w, co,
                             kh, kw, ph, pw, total, stream, relu);
}
