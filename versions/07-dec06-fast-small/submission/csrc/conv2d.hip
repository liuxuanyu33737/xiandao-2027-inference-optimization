// Direct convolution with a shared-memory tiled 3x3 fast path.
// gfx936 has no MFMA (matrix core) instructions, so this uses the native
// FP32 VALU FMA path with explicit input/weight reuse in LDS.
#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
constexpr int TILE_H = 16;
constexpr int TILE_W = 16;
constexpr int OC_TILE = 16;
constexpr int IC_TILE = 8;

__global__ void conv2d_naive_kernel(const float* __restrict__ input,
                                    const float* __restrict__ weight,
                                    const float* __restrict__ bias,
                                    float* __restrict__ output,
                                    int64_t ci, int64_t h, int64_t w,
                                    int64_t co, int64_t kh, int64_t kw,
                                    int64_t ph, int64_t pw, int64_t total,
                                    int relu) {
    const int64_t oh = h + 2 * ph - kh + 1, ow = w + 2 * pw - kw + 1;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t ox = index % ow, oy = (index / ow) % oh;
        const int64_t oc = (index / (ow * oh)) % co, batch = index / (ow * oh * co);
        float value = bias ? bias[oc] : 0.0f;
        for (int64_t ic = 0; ic < ci; ++ic) {
            for (int64_t ky = 0; ky < kh; ++ky) {
                const int64_t iy = oy + ky - ph;
                if (iy < 0 || iy >= h) continue;
                for (int64_t kx = 0; kx < kw; ++kx) {
                    const int64_t ix = ox + kx - pw;
                    if (ix >= 0 && ix < w) {
                        value += input[((batch * ci + ic) * h + iy) * w + ix] *
                                 weight[((oc * ci + ic) * kh + ky) * kw + kx];
                    }
                }
            }
        }
        if (relu && value < 0.0f) value = 0.0f;
        output[index] = value;
    }
}

// One block: 4 output channels x 8x32 output tile, 8 input channels at a time.
// Threads = 256 (8 x 32).  Input is loaded once per 8-channel chunk and reused
// by all 4 output channels; weights live in LDS as well.
__global__ __launch_bounds__(256) void conv2d_tiled_kernel(
        const float* __restrict__ input, const float* __restrict__ weight,
        const float* __restrict__ bias, float* __restrict__ output,
        int64_t ci, int64_t h, int64_t w, int64_t co, int relu) {
    __shared__ float s_in[IC_TILE][TILE_H + 2][TILE_W + 2];
    __shared__ float s_w[OC_TILE][IC_TILE][9];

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
            s_in[ic][yy][xx] = v;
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
            s_w[o][ic][k] = v;
        }
        __syncthreads();

        if (oy < h && ox < w) {
#pragma unroll
            for (int ic = 0; ic < IC_TILE; ++ic) {
                if (ic >= ic_count) break;
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const float* row = &s_in[ic][ty + ky][tx];
#pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const float a = row[kx];
#pragma unroll
                        for (int o = 0; o < OC_TILE; ++o) {
                            acc[o] += a * s_w[o][ic][ky * 3 + kx];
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

int launch_conv2d_hip(const float* input, const float* weight, const float* bias,
                     float* output, int64_t ci, int64_t h, int64_t w,
                     int64_t co, int64_t kh, int64_t kw, int64_t ph, int64_t pw,
                     int64_t total, uintptr_t stream, int relu = 0) {
    if (kh == 3 && kw == 3 && ph == 1 && pw == 1 && co % OC_TILE == 0 && ci > 0) {
        const int tiles_x = static_cast<int>((w + TILE_W - 1) / TILE_W);
        const int tiles_y = static_cast<int>((h + TILE_H - 1) / TILE_H);
        const dim3 grid(tiles_x * tiles_y, static_cast<unsigned>(co / OC_TILE),
                        static_cast<unsigned>(total / (co * h * w)));
        hipLaunchKernelGGL(conv2d_tiled_kernel, grid, dim3(256), 0,
                           reinterpret_cast<hipStream_t>(stream), input, weight, bias,
                           output, ci, h, w, co, relu);
        return static_cast<int>(hipGetLastError());
    }

    const unsigned int blocks = static_cast<unsigned int>((total + 255) / 256 > 65535
                                    ? 65535 : (total + 255) / 256);
    hipLaunchKernelGGL(conv2d_naive_kernel, dim3(blocks), dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), input, weight, bias,
                       output, ci, h, w, co, kh, kw, ph, pw, total, relu);
    return static_cast<int>(hipGetLastError());
}
