// FP16 3x3 conv, two output pixels per thread.
// The paired pixels make every shared-memory read a 4-byte aligned half2,
// which removes the 2-way bank conflicts of the single-pixel kernel and halves
// the weight traffic per output.
namespace {

constexpr int P2_TH = 16;   // output rows per block
constexpr int P2_TW = 32;   // output cols per block (2 per thread)
constexpr int P2_OC = 16;   // output channels per block
constexpr int P2_IC = 8;    // input channels per chunk

__global__ __launch_bounds__(256) void conv2d_fp16p2_kernel(
        const float* __restrict__ input, const float* __restrict__ weight,
        const float* __restrict__ bias, float* __restrict__ output,
        int64_t ci, int64_t h, int64_t w, int64_t co, int relu) {
    __shared__ __align__(16) __half s_in[P2_IC][P2_TH + 2][P2_TW + 2];
    __shared__ __align__(16) __half2 s_w2[P2_OC][P2_IC / 2][9];

    const int tid = threadIdx.x;
    const int tx = tid % 16;
    const int ty = tid / 16;
    const int tiles_x = static_cast<int>((w + P2_TW - 1) / P2_TW);
    const int tile = static_cast<int>(blockIdx.x);
    const int ty0 = (tile / tiles_x) * P2_TH;
    const int tx0 = (tile % tiles_x) * P2_TW;
    const int oc0 = static_cast<int>(blockIdx.y) * P2_OC;
    const int batch = static_cast<int>(blockIdx.z);

    const int oy = ty0 + ty;
    const int ox0 = tx0 + 2 * tx;
    float acc0[P2_OC];
    float acc1[P2_OC];
#pragma unroll
    for (int o = 0; o < P2_OC; ++o) {
        const float b = (oc0 + o < co && bias) ? bias[oc0 + o] : 0.0f;
        acc0[o] = b;
        acc1[o] = b;
    }

    const int in_elems = P2_IC * (P2_TH + 2) * (P2_TW + 2);
    for (int ic0 = 0; ic0 < ci; ic0 += P2_IC) {
        const int ic_count = static_cast<int>(ci - ic0 < P2_IC ? ci - ic0 : P2_IC);

        for (int idx = tid; idx < in_elems; idx += 256) {
            const int xx = idx % (P2_TW + 2);
            const int yy = (idx / (P2_TW + 2)) % (P2_TH + 2);
            const int ic = idx / ((P2_TW + 2) * (P2_TH + 2));
            const int iy = ty0 + yy - 1;
            const int ix = tx0 + xx - 1;
            float v = 0.0f;
            if (ic < ic_count && iy >= 0 && iy < h && ix >= 0 && ix < w) {
                v = input[((batch * ci + ic0 + ic) * h + iy) * w + ix];
            }
            s_in[ic][yy][xx] = __float2half(v);
        }

        const int w2_elems = P2_OC * (P2_IC / 2) * 9;
        for (int idx = tid; idx < w2_elems; idx += 256) {
            const int k = idx % 9;
            const int cp = (idx / 9) % (P2_IC / 2);
            const int o = idx / (9 * (P2_IC / 2));
            const int oc = oc0 + o;
            __half lo = __float2half(0.0f);
            __half hi = __float2half(0.0f);
            if (oc < co) {
                const int ic = cp * 2;
                if (ic < ic_count) {
                    lo = __float2half(weight[((oc * ci + ic0 + ic) * 3 + (k / 3)) * 3 + (k % 3)]);
                }
                if (ic + 1 < ic_count) {
                    hi = __float2half(weight[((oc * ci + ic0 + ic + 1) * 3 + (k / 3)) * 3 + (k % 3)]);
                }
            }
            s_w2[o][cp][k] = __halves2half2(lo, hi);
        }
        __syncthreads();

        if (oy < h) {
#pragma unroll
            for (int ic = 0; ic < P2_IC; ic += 2) {
                if (ic >= ic_count) break;
#pragma unroll
                for (int ky = 0; ky < 3; ++ky) {
                    const __half2* ra = reinterpret_cast<const __half2*>(
                        &s_in[ic][ty + ky][2 * tx]);
                    const __half2* rb = reinterpret_cast<const __half2*>(
                        &s_in[ic + 1][ty + ky][2 * tx]);
                    // columns 2tx..2tx+3 of both channel rows
                    const __half2 a0 = ra[0];
                    const __half2 a1 = ra[1];
                    const __half2 b0 = rb[0];
                    const __half2 b1 = rb[1];
                    const __half ax0 = __low2half(a0), ax1 = __high2half(a0),
                                 ax2 = __low2half(a1);
                    const __half bx0 = __high2half(a0), bx1 = __low2half(a1),
                                 bx2 = __high2half(a1);
                    const __half ay0 = __low2half(b0), ay1 = __high2half(b0),
                                 ay2 = __low2half(b1);
                    const __half by0 = __high2half(b0), by1 = __low2half(b1),
                                 by2 = __high2half(b1);
#pragma unroll
                    for (int kx = 0; kx < 3; ++kx) {
                        const __half va = (kx == 0) ? ax0 : ((kx == 1) ? ax1 : ax2);
                        const __half vb = (kx == 0) ? bx0 : ((kx == 1) ? bx1 : bx2);
                        const __half wa = (kx == 0) ? ay0 : ((kx == 1) ? ay1 : ay2);
                        const __half wb = (kx == 0) ? by0 : ((kx == 1) ? by1 : by2);
                        const __half2 pa = __halves2half2(va, wa);
                        const __half2 pb = __halves2half2(vb, wb);
#pragma unroll
                        for (int o = 0; o < P2_OC; ++o) {
                            const __half2 wv = s_w2[o][ic >> 1][ky * 3 + kx];
                            acc0[o] = __builtin_amdgcn_fdot2(pa, wv, acc0[o], false);
                            acc1[o] = __builtin_amdgcn_fdot2(pb, wv, acc1[o], false);
                        }
                    }
                }
            }
        }
        if (ic0 + P2_IC >= ci) break;
        __syncthreads();
    }

    if (oy < h) {
#pragma unroll
        for (int o = 0; o < P2_OC; ++o) {
            const int oc = oc0 + o;
            if (oc >= co) continue;
            float v0 = acc0[o];
            float v1 = acc1[o];
            if (relu) {
                if (v0 < 0.0f) v0 = 0.0f;
                if (v1 < 0.0f) v1 = 0.0f;
            }
            const int64_t base = (static_cast<int64_t>(batch) * co + oc) * h * w
                                 + static_cast<int64_t>(oy) * w;
            if (ox0 < w) output[base + ox0] = v0;
            if (ox0 + 1 < w) output[base + ox0 + 1] = v1;
        }
    }
}

}  // namespace

int launch_conv2d_hip_fp16p2(const float* input, const float* weight, const float* bias,
                             float* output, int64_t ci, int64_t h, int64_t w,
                             int64_t co, uintptr_t stream, int relu) {
    const int tiles_x = static_cast<int>((w + P2_TW - 1) / P2_TW);
    const int tiles_y = static_cast<int>((h + P2_TH - 1) / P2_TH);
    const dim3 grid(tiles_x * tiles_y, static_cast<unsigned>(co / P2_OC),
                    static_cast<unsigned>(1));
    const int64_t n = 1;
    (void)n;
    hipLaunchKernelGGL(conv2d_fp16p2_kernel, grid, dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), input, weight, bias,
                       output, ci, h, w, co, relu);
    return static_cast<int>(hipGetLastError());
}

int launch_conv2d_hip_fp16p2_batch(const float* input, const float* weight,
                                   const float* bias, float* output, int64_t ci,
                                   int64_t h, int64_t w, int64_t co, int64_t batch,
                                   uintptr_t stream, int relu) {
    const int tiles_x = static_cast<int>((w + P2_TW - 1) / P2_TW);
    const int tiles_y = static_cast<int>((h + P2_TH - 1) / P2_TH);
    const dim3 grid(tiles_x * tiles_y, static_cast<unsigned>(co / P2_OC),
                    static_cast<unsigned>(batch));
    hipLaunchKernelGGL(conv2d_fp16p2_kernel, grid, dim3(256), 0,
                       reinterpret_cast<hipStream_t>(stream), input, weight, bias,
                       output, ci, h, w, co, relu);
    return static_cast<int>(hipGetLastError());
}