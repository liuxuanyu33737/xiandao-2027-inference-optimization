// Full UNet forward on HIP, no PyTorch, fixed 128x128 single-channel input.
#include "conv2d_fp16.hip"
#include "conv2d_fp16p2.hip"
#include "conv2d_dilated.hip"
#define SPEED08_MMAC_PACKED
#include "conv_mmac.hip"

#include <cstdint>
#include <cstddef>
#ifdef PRA_PROFILE
#include <chrono>
#include <cstdio>
#endif

namespace {
constexpr int kLayers = 15;
constexpr int kMaxBatch = 100;
constexpr int kH = 128;
constexpr int kW = 128;

const int kCI[kLayers] = {1, 16, 16, 32, 32, 64, 64, 112, 192, 64, 96, 32, 48, 16, 16};
const int kCO[kLayers] = {16, 16, 32, 32, 64, 64, 112, 128, 64, 64, 32, 32, 16, 16, 1};
const int kK[kLayers] = {3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1};

struct Weights {
    float* w[kLayers];
    float* b[kLayers];
    float* wblock;
    float* arena;
    size_t arena_floats;
    uint8_t* mask;
};

#include "fast_edges.hip"

int blocks_for(int64_t total) {
    int64_t blocks = (total + 255) / 256;
    return static_cast<int>(blocks > 65535 ? 65535 : blocks);
}

__global__ void relu_kernel(float* x, int64_t total) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}

__global__ void maxpool2_kernel(const float* in, float* out, int64_t n,
                                int64_t c, int64_t h, int64_t w) {
    const int64_t oh = h / 2, ow = w / 2;
    const int64_t total = n * c * oh * ow;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t ox = index % ow;
        const int64_t oy = (index / ow) % oh;
        const int64_t cc = (index / (ow * oh)) % c;
        const int64_t bb = index / (ow * oh * c);
        const int64_t base = ((bb * c + cc) * h + oy * 2) * w + ox * 2;
        const float a = in[base];
        const float b = in[base + 1];
        const float d = in[base + w];
        const float e = in[base + w + 1];
        out[index] = fmaxf(fmaxf(a, b), fmaxf(d, e));
    }
}

__global__ void upsample2_kernel(const float* in, float* out, int64_t n,
                                 int64_t c, int64_t h, int64_t w) {
    const int64_t oh = h * 2, ow = w * 2;
    const int64_t total = n * c * oh * ow;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t ox = index % ow;
        const int64_t oy = (index / ow) % oh;
        const int64_t cc = (index / (ow * oh)) % c;
        const int64_t bb = index / (ow * oh * c);
        out[index] = in[((bb * c + cc) * h + oy / 2) * w + ox / 2];
    }
}

__global__ void concat_kernel(const float* a, const float* b, float* out,
                              int64_t n, int64_t ca, int64_t cb,
                              int64_t h, int64_t w) {
    const int64_t ct = ca + cb;
    const int64_t spatial = h * w;
    const int64_t total = n * ct * spatial;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t cc = (index / spatial) % ct;
        const int64_t bb = index / (spatial * ct);
        const int64_t s = index % spatial;
        if (cc < ca) {
            out[index] = a[(bb * ca + cc) * spatial + s];
        } else {
            out[index] = b[(bb * cb + (cc - ca)) * spatial + s];
        }
    }
}

__global__ void upsample_concat_kernel(const float* low, const float* skip, float* out,
                                       int64_t n, int64_t ca, int64_t cb,
                                       int64_t h, int64_t w) {
    const int64_t oh = h * 2, ow = w * 2;
    const int64_t ct = ca + cb;
    const int64_t low_spatial = h * w;
    const int64_t out_spatial = oh * ow;
    const int64_t total = n * ct * out_spatial;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t ox = index % ow;
        const int64_t oy = (index / ow) % oh;
        const int64_t cc = (index / out_spatial) % ct;
        const int64_t bb = index / (out_spatial * ct);
        if (cc < ca) {
            out[index] = low[(bb * ca + cc) * low_spatial + (oy / 2) * w + ox / 2];
        } else {
            out[index] = skip[(bb * cb + (cc - ca)) * out_spatial + oy * ow + ox];
        }
    }
}

__global__ void mask_from_logits_kernel(const float* logits, uint8_t* out,
                                       int64_t total, float threshold_logit) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = logits[i] > threshold_logit ? 1 : 0;
    }
}

int conv(const float* in, const float* w, const float* b, float* out,
         int64_t n, int ci, int h, int w_, int co, int k, int pad, int relu = 0, int dilation = 1) {
    if (ci==1 && co==16 && k==3 && h==128 && w_==128 && pad==1 && relu && dilation==1){
        hipLaunchKernelGGL(fast_edges::first,dim3(64,4,static_cast<unsigned>(n)),dim3(256),0,0,in,w,b,out);
        return static_cast<int>(hipGetLastError());
    }
    if (k == 3 && ci % 16 == 0 && co % 16 == 0 && h == w_ && b) {
        if (h == 16 && dilation == 2)
            return speed08_mmac::launch<16, 2>(in, w, b, out, n, ci, co, relu);
        if (h == 32 && dilation == 1)
            return speed08_mmac::launch<32, 1>(in, w, b, out, n, ci, co, relu);
        if (h == 64 && dilation == 1)
            return speed08_mmac::launch<64, 1>(in, w, b, out, n, ci, co, relu);
        if (h == 128 && dilation == 1)
            return speed08_mmac::launch<128, 1>(in, w, b, out, n, ci, co, relu);
    }
    if (dilation == 2) return launch_conv2d_hip_fp16_dilated(in,w,b,out,n,ci,h,w_,co,relu);
    const int64_t oh = h + 2 * pad - k + 1;
    const int64_t ow = w_ + 2 * pad - k + 1;
    if (k == 3 && pad == 1 && ci > 1 && co % 16 == 0 && out != nullptr) {
        return launch_conv2d_hip_fp16p2_batch(in, w, b, out, ci, h, w_, co, n, 0, relu);
    }
    return launch_conv2d_hip_fp16(in, w, b, out, ci, h, w_, co, k, k, pad, pad,
                             n * co * oh * ow, 0, relu);
}

template<int Side>
int fused_block(const Weights* p,int layer,const float* low,const float* skip,float* tmp,float* out,
                int n,int ca,int cb,int co,const int* ids=nullptr) {
    int st=speed08_mmac::launch<Side,1,true>(low,p->w[layer],p->b[layer],tmp,n,ca+cb,kCO[layer],true,skip,ca,ids);
    if(st)return st;
    return conv(tmp,p->w[layer+1],p->b[layer+1],out,n,kCI[layer+1],Side,Side,co,3,1,1);
}

int relu(float* x, int64_t total) {
    hipLaunchKernelGGL(relu_kernel, dim3(blocks_for(total)), dim3(256), 0, 0, x, total);
    return static_cast<int>(hipGetLastError());
}

int maxpool2(const float* in, float* out, int64_t n, int64_t c, int64_t h, int64_t w) {
    const int64_t total = n * c * (h / 2) * (w / 2);
    hipLaunchKernelGGL(maxpool2_kernel, dim3(blocks_for(total)), dim3(256), 0, 0,
                       in, out, n, c, h, w);
    return static_cast<int>(hipGetLastError());
}

int upsample2(const float* in, float* out, int64_t n, int64_t c, int64_t h, int64_t w) {
    const int64_t total = n * c * (h * 2) * (w * 2);
    hipLaunchKernelGGL(upsample2_kernel, dim3(blocks_for(total)), dim3(256), 0, 0,
                       in, out, n, c, h, w);
    return static_cast<int>(hipGetLastError());
}

int concat(const float* a, const float* b, float* out, int64_t n,
           int64_t ca, int64_t cb, int64_t h, int64_t w) {
    const int64_t total = n * (ca + cb) * h * w;
    hipLaunchKernelGGL(concat_kernel, dim3(blocks_for(total)), dim3(256), 0, 0,
                       a, b, out, n, ca, cb, h, w);
    return static_cast<int>(hipGetLastError());
}

int upsample_concat(const float* low, const float* skip, float* out,
                    int64_t n, int64_t ca, int64_t cb, int64_t h, int64_t w) {
    const int64_t total = n * (ca + cb) * (h * 2) * (w * 2);
    if(ca==128 && cb==64 && h==16 && w==16) {
        hipLaunchKernelGGL((fast_edges::upcat<128,64,16>),dim3(blocks_for(total)),dim3(256),0,0,low,skip,out,static_cast<int>(total));
    } else if(ca==64 && cb==32 && h==32 && w==32) {
        hipLaunchKernelGGL((fast_edges::upcat<64,32,32>),dim3(blocks_for(total)),dim3(256),0,0,low,skip,out,static_cast<int>(total));
    } else if(ca==32 && cb==16 && h==64 && w==64) {
        hipLaunchKernelGGL((fast_edges::upcat<32,16,64>),dim3(blocks_for(total)),dim3(256),0,0,low,skip,out,static_cast<int>(total));
    } else {
    hipLaunchKernelGGL(upsample_concat_kernel, dim3(blocks_for(total)), dim3(256), 0, 0,
                       low, skip, out, n, ca, cb, h, w);
    }
    return static_cast<int>(hipGetLastError());
}

int block(const Weights* p, int layer, const float* in, float* tmp, float* out,
          int64_t n, int ci, int h, int w, int co) {
    int status = conv(in, p->w[layer], p->b[layer], tmp, n, ci, h, w, kCO[layer], 3, 1, 1, layer == 6 ? 2 : 1);
    if (status != 0) return status;
    status = conv(tmp, p->w[layer + 1], p->b[layer + 1], out, n, kCI[layer+1], h, w, co, 3, 1, 1, layer == 6 ? 2 : 1);
    return status;
}

int upload(const float* src, size_t count, float** dst) {
    if (hipMalloc(reinterpret_cast<void**>(dst), count * sizeof(float)) != hipSuccess) {
        return 1;
    }
    return hipMemcpy(*dst, src, count * sizeof(float), hipMemcpyHostToDevice) == hipSuccess ? 0 : 2;
}

// Buffer sizes are batch-dependent.  The largest batch determines arena capacity.
size_t buffer_sizes(int64_t n, size_t* sizes) {
    const size_t H = 128, W = 128;
    sizes[0] = static_cast<size_t>(n) * 1 * H * W;      // input
    sizes[1] = static_cast<size_t>(n) * 16 * H * W;     // c1
    sizes[2] = static_cast<size_t>(n) * 16 * 64 * 64;   // p1
    sizes[3] = static_cast<size_t>(n) * 32 * 64 * 64;   // c2
    sizes[4] = static_cast<size_t>(n) * 32 * 32 * 32;   // p2
    sizes[5] = static_cast<size_t>(n) * 64 * 32 * 32;   // c3
    sizes[6] = static_cast<size_t>(n) * 64 * 16 * 16;   // p3
    sizes[7] = static_cast<size_t>(n) * 128 * 16 * 16;  // c4
    sizes[8] = 0;                                       // up4, fused into concat
    sizes[9] = static_cast<size_t>(n) * 192 * 32 * 32;  // cat3
    sizes[10] = static_cast<size_t>(n) * 64 * 32 * 32;  // c5
    sizes[11] = 0;                                      // up5, fused into concat
    sizes[12] = static_cast<size_t>(n) * 96 * 64 * 64;  // cat2
    sizes[13] = static_cast<size_t>(n) * 32 * 64 * 64;  // c6
    sizes[14] = 0;                                      // up6, fused into concat
    sizes[15] = static_cast<size_t>(n) * 48 * H * W;    // cat1
    sizes[16] = static_cast<size_t>(n) * 16 * H * W;    // c7
    sizes[17] = static_cast<size_t>(n) * 1 * H * W;     // output
    sizes[18] = static_cast<size_t>(n) * 16 * H * W;    // tmp
    return static_cast<size_t>(n) * kH * kW * 72 + n + 1;
}
}  // namespace

extern "C" void* unet_create(const float* const* weights, const float* const* biases) {
    auto* p = new Weights();
    p->wblock = nullptr;
    p->arena = nullptr;
    p->arena_floats = 0;
    p->mask = nullptr;
    for (int i = 0; i < kLayers; ++i) {
        const size_t wc = static_cast<size_t>(kCO[i] * kCI[i] * kK[i] * kK[i]);
        const size_t bc = static_cast<size_t>(kCO[i]);
        if (upload(weights[i], wc, &p->w[i]) != 0 || upload(biases[i], bc, &p->b[i]) != 0) {
            for (int j = 0; j <= i; ++j) {
                if (p->w[j]) hipFree(p->w[j]);
                if (p->b[j]) hipFree(p->b[j]);
            }
            delete p;
            return nullptr;
        }
    }

    size_t sizes[19];
    p->arena_floats = buffer_sizes(kMaxBatch, sizes);
    if (hipMalloc(reinterpret_cast<void**>(&p->arena),
                  p->arena_floats * sizeof(float)) != hipSuccess) {
        p->arena = nullptr;
        for (int i = 0; i < kLayers; ++i) {
            hipFree(p->w[i]);
            hipFree(p->b[i]);
        }
        delete p;
        return nullptr;
    }
    if (hipMalloc(reinterpret_cast<void**>(&p->mask),
                  static_cast<size_t>(kMaxBatch) * kH * kW) != hipSuccess) {
        p->mask = nullptr;
        hipFree(p->arena);
        p->arena = nullptr;
        for (int i = 0; i < kLayers; ++i) {
            hipFree(p->w[i]);
            hipFree(p->b[i]);
        }
        delete p;
        return nullptr;
    }
    return p;
}

// One allocation + one H2D copy for all 15 layers, laid out as
// [w0][b0][w1][b1]... exactly like weights/model.bin on disk.
extern "C" void* unet_create_packed(const float* packed) {
    size_t total = 0;
    for (int i = 0; i < kLayers; ++i) {
        total += static_cast<size_t>(kCO[i]) * kCI[i] * kK[i] * kK[i];
        total += static_cast<size_t>(kCO[i]);
    }
    auto* p = new Weights();
    p->wblock = nullptr;
    p->arena = nullptr;
    p->arena_floats = 0;
    p->mask = nullptr;
    for (int i = 0; i < kLayers; ++i) {
        p->w[i] = nullptr;
        p->b[i] = nullptr;
    }
#ifdef PRA_PROFILE
    const auto t0 = std::chrono::steady_clock::now();
#endif
    float* block = nullptr;
    if (hipMalloc(reinterpret_cast<void**>(&block), total * sizeof(float)) != hipSuccess) {
        delete p;
        return nullptr;
    }
    if (hipMemcpy(block, packed, total * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        hipFree(block);
        delete p;
        return nullptr;
    }
#ifdef PRA_PROFILE
    const auto t1 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[profile] w-upload    %.4f s\n",
                 std::chrono::duration<double>(t1 - t0).count());
#endif
    p->wblock = block;
    size_t off = 0;
    for (int i = 0; i < kLayers; ++i) {
        const size_t wc = static_cast<size_t>(kCO[i]) * kCI[i] * kK[i] * kK[i];
        p->w[i] = block + off;
        off += wc;
        p->b[i] = block + off;
        off += static_cast<size_t>(kCO[i]);
    }
    size_t sizes[19];
    p->arena_floats = buffer_sizes(kMaxBatch, sizes);
#ifndef PRA_SKIP_ARENA
    if (hipMalloc(reinterpret_cast<void**>(&p->arena),
                  p->arena_floats * sizeof(float)) != hipSuccess) {
        p->arena = nullptr;
        hipFree(p->wblock);
        delete p;
        return nullptr;
    }
#ifdef PRA_PROFILE
    const auto t2 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[profile] arena-malloc %.4f s (%.1f MiB)\n",
                 std::chrono::duration<double>(t2 - t1).count(),
                 p->arena_floats * sizeof(float) / 1048576.0);
#endif
    if (hipMalloc(reinterpret_cast<void**>(&p->mask),
                  static_cast<size_t>(kMaxBatch) * kH * kW) != hipSuccess) {
        p->mask = nullptr;
        hipFree(p->arena);
        p->arena = nullptr;
        hipFree(p->wblock);
        delete p;
        return nullptr;
    }
#ifdef PRA_PROFILE
    const auto t3 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "[profile] mask-malloc  %.4f s\n",
                 std::chrono::duration<double>(t3 - t2).count());
#endif
#else
    p->mask = nullptr;
#endif
    return p;
}

extern "C" void unet_destroy(void* handle) {
    auto* p = static_cast<Weights*>(handle);
    if (p == nullptr) return;
    if (p->arena) hipFree(p->arena);
    if (p->mask) hipFree(p->mask);
    if (p->wblock != nullptr) {
        hipFree(p->wblock);
    } else {
        for (int i = 0; i < kLayers; ++i) {
            hipFree(p->w[i]);
            hipFree(p->b[i]);
        }
    }
    delete p;
}

#define FAULT_STREAMING
#include "attention.hip"
extern "C" int unet_forward(void* handle, const float* input, float* output, int64_t n) {
    if (handle == nullptr || input == nullptr || output == nullptr || n <= 0 || n > kMaxBatch) {
        return 1;
    }
    auto* p = static_cast<Weights*>(handle);
    if (p->arena == nullptr) return 2;

    size_t sizes[19];
    const size_t total = buffer_sizes(n, sizes);
    if (total > p->arena_floats) return 2;

    float* arena = p->arena;
    const size_t plane = static_cast<size_t>(n) * kH * kW;
    float* d_in = arena + 16 * plane;
    float* c1 = arena + 48 * plane;
    float* p1 = arena + 8 * plane;
    float* c2 = arena + 24 * plane;
    float* p2 = arena + 4 * plane;
    float* c3 = arena + 12 * plane;
    float* p3 = arena + 2 * plane;
    float* c4 = arena + 16 * plane;
    float* up4 = arena + 0 * plane;
    float* cat3 = arena + 0 * plane;
    float* c5 = arena + 32 * plane;
    float* up5 = arena + 0 * plane;
    float* cat2 = arena + 0 * plane;
    float* c6 = arena + 64 * plane;
    float* up6 = arena + 0 * plane;
    float* cat1 = arena + 0 * plane;
    float* c7 = arena + 0 * plane;
    float* d_out = arena + 16 * plane;
    float* tmp = arena + 0 * plane;

    if (hipMemcpy(d_in, input, sizes[0] * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return 3;
    }
    int st = 0;
    tmp = arena + 0 * plane;
    if ((st = block(p, 0, d_in, tmp, c1, n, 1, 128, 128, 16)) != 0) goto done;
    if ((st = maxpool2(c1, p1, n, 16, 128, 128)) != 0) goto done;
    tmp = arena + 0 * plane;
    if ((st = block(p, 2, p1, tmp, c2, n, 16, 64, 64, 32)) != 0) goto done;
    if ((st = maxpool2(c2, p2, n, 32, 64, 64)) != 0) goto done;
    tmp = arena + 0 * plane;
    if ((st = block(p, 4, p2, tmp, c3, n, 32, 32, 32, 64)) != 0) goto done;
    if ((st = maxpool2(c3, p3, n, 64, 32, 32)) != 0) goto done;
    tmp = arena + 0 * plane;
    if ((st = block(p, 6, p3, tmp, c4, n, 64, 16, 16, 128)) != 0) goto done;
    if ((st = fault_attention::apply(c4, arena, static_cast<int>(n))) != 0) goto done;

    tmp = arena + 12 * plane;
    if ((st = (tmp=arena+0*plane, fused_block<32>(p,8,c4,c3,tmp,c5,n,128,64,64))) != 0) goto done;

    tmp = arena + 24 * plane;
    if ((st = (tmp=arena+0*plane, fused_block<64>(p,10,c5,c2,tmp,c6,n,64,32,32))) != 0) goto done;

    tmp = arena + 48 * plane;
    if ((st = (tmp=arena+16*plane, fused_block<128>(p,12,c6,c1,tmp,c7,n,32,16,16))) != 0) goto done;
    if ((st = conv(c7, p->w[14], p->b[14], d_out, n, 16, 128, 128, 1, 1, 0, 0)) != 0) goto done;
    if (hipDeviceSynchronize() != hipSuccess) { st = 4; goto done; }
    if (hipMemcpy(output, d_out, sizes[17] * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        st = 5;
    }

done:
    return st;
}

#include "exit_ops.hip"
extern "C" int unet_forward_ee(void* handle,const float* input,uint8_t* output,
                              int64_t n,float threshold_logit,float gate_cut) {
    if (handle == nullptr || input == nullptr || output == nullptr || n <= 0 || n > kMaxBatch) {
        return 1;
    }
    auto* p = static_cast<Weights*>(handle);
    if (p->arena == nullptr) return 2;

    size_t sizes[19];
    const size_t total = buffer_sizes(n, sizes);
    if (total > p->arena_floats) return 2;

    float* arena = p->arena;
    const size_t plane = static_cast<size_t>(n) * kH * kW;
    float* d_in = arena + 16 * plane;
    float* c1 = arena + 48 * plane;
    float* p1 = arena + 8 * plane;
    float* c2 = arena + 24 * plane;
    float* p2 = arena + 4 * plane;
    float* c3 = arena + 12 * plane;
    float* p3 = arena + 2 * plane;
    float* c4 = arena + 16 * plane;
    float* up4 = arena + 0 * plane;
    float* cat3 = arena + 0 * plane;
    float* c5 = arena + 32 * plane;
    float* up5 = arena + 0 * plane;
    float* cat2 = arena + 0 * plane;
    float* c6 = arena + 64 * plane;
    float* up6 = arena + 0 * plane;
    float* cat1 = arena + 0 * plane;
    float* c7 = arena + 0 * plane;
    float* d_out = arena + 16 * plane;
    float* tmp = arena + 0 * plane;

#ifdef PRA_PROFILE
    static int s_call = 0;
    const bool timing = (s_call++ % 3) == 1 && n == kMaxBatch;
    auto last = std::chrono::steady_clock::now();
#define PRA_STAGE(name) \
    do { \
        if (timing && hipDeviceSynchronize() == hipSuccess) { \
            const auto now = std::chrono::steady_clock::now(); \
            std::fprintf(stderr, "[layer] %-8s %7.3f ms\n", name, \
                         std::chrono::duration<double, std::milli>(now - last).count()); \
            last = now; \
        } \
    } while (0)
#else
#define PRA_STAGE(name) do {} while (0)
#endif

    if (hipMemcpy(d_in, input, sizes[0] * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        return 3;
    }
    int st = 0;
    tmp = arena + 0 * plane;
    if ((st = block(p, 0, d_in, tmp, c1, n, 1, 128, 128, 16)) != 0) goto done;
    PRA_STAGE("block0");
    if ((st = maxpool2(c1, p1, n, 16, 128, 128)) != 0) goto done;
    PRA_STAGE("pool1");
    tmp = arena + 0 * plane;
    if ((st = block(p, 2, p1, tmp, c2, n, 16, 64, 64, 32)) != 0) goto done;
    PRA_STAGE("block1");
    if ((st = maxpool2(c2, p2, n, 32, 64, 64)) != 0) goto done;
    PRA_STAGE("pool2");
    tmp = arena + 0 * plane;
    if ((st = block(p, 4, p2, tmp, c3, n, 32, 32, 32, 64)) != 0) goto done;
    PRA_STAGE("block2");
    if ((st = maxpool2(c3, p3, n, 64, 32, 32)) != 0) goto done;
    PRA_STAGE("pool3");
    tmp = arena + 0 * plane;
    if ((st = block(p, 6, p3, tmp, c4, n, 64, 16, 16, 128)) != 0) goto done;
    PRA_STAGE("bridge");
    if ((st = fault_attention::apply(c4, arena, static_cast<int>(n))) != 0) goto done;

    PRA_STAGE("upcat3");
    tmp = arena + 12 * plane;
    if ((st = (tmp=arena+0*plane, fused_block<32>(p,8,c4,c3,tmp,c5,n,128,64,64))) != 0) goto done;
    PRA_STAGE("dec3");

    PRA_STAGE("upcat2");
    tmp = arena + 24 * plane;
    if ((st = (tmp=arena+0*plane, fused_block<64>(p,10,c5,c2,tmp,c6,n,64,32,32))) != 0) goto done;
    PRA_STAGE("dec2");
    {
        int hard=static_cast<int>(n);
        int* layout=reinterpret_cast<int*>(arena+72*plane);
        const bool conditional=(gate_cut>-1.e19f && gate_cut<1.e19f);
        if(gate_cut<=-1.e19f)hard=0;
        if(conditional){
            float* scores=arena+32*plane;
            hipLaunchKernelGGL(early_exit::channel_score,dim3(32,n),dim3(256),0,0,c6,scores);
            if(hipGetLastError()!=hipSuccess)return 31;
            hipLaunchKernelGGL(early_exit::partition_images,dim3(1),dim3(128),0,0,scores,layout,static_cast<int>(n),gate_cut);
            if(hipGetLastError()!=hipSuccess || hipMemcpy(&hard,layout,sizeof(int),hipMemcpyDeviceToHost)!=hipSuccess)return 32;
            if(hard<0 || hard>n)return 33;
        }
        early_exit::early_images+=n-hard;
        early_exit::late_images+=hard;
        if(hard<n){
            const int* easy_ids=(hard>0)?layout+1+hard:nullptr;
            hipLaunchKernelGGL(early_exit::early_mask,dim3(16,n-hard),dim3(256),0,0,
                               c1,c6,p->mask,easy_ids,threshold_logit);
            if(hipGetLastError()!=hipSuccess)return 34;
        }
        if(hard>0){
            const int* hard_ids=(hard<n)?layout+1:nullptr;
            tmp=arena+16*plane;
            if((st=fused_block<128>(p,12,c6,c1,tmp,c7,hard,32,16,16,hard_ids))!=0)goto done;
            hipLaunchKernelGGL(fast_edges::head,dim3(blocks_for(hard*16384)),dim3(256),0,0,
                               c7,p->w[14],p->b[14],p->mask,hard*16384,threshold_logit,hard_ids);
        }
    }
    if (hipGetLastError() != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        st = 4;
        goto done;
    }
    if (hipMemcpy(output, p->mask, sizes[17], hipMemcpyDeviceToHost) != hipSuccess) {
        st = 5;
    }

done:
    return st;
}

extern "C" int unet_forward_uint8(void* handle,const float* input,uint8_t* output,int64_t n,float threshold){
    return unet_forward_ee(handle,input,output,n,threshold,1.e20f);
}

