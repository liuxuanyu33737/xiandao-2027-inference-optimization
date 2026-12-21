#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

extern "C" int launch_conv2d_hip(const float*, const float*, const float*, float*,
    int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,uintptr_t,int);

void check(hipError_t error) {
    if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template<class T>
class DeviceBuffer {
public:
    T* data = nullptr;
    explicit DeviceBuffer(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&data), n*sizeof(T))); }
    ~DeviceBuffer() { if (data) (void)hipFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__global__ void relu_in_place(float* values, size_t count) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count && values[i] < 0.f) values[i] = 0.f;
    return;
}

__global__ void pool2(const float* in, float* out, size_t count, int h, int w) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    int ow = w/2, oh = h/2;
    size_t x = i%ow, y = (i/ow)%oh, plane = i/(size_t(ow)*oh);
    size_t p = (plane*h + y*2)*w + x*2;
    out[i] = fmaxf(fmaxf(in[p],in[p+1]), fmaxf(in[p+w],in[p+w+1]));
}

__global__ void upsample_and_concat(const float* low, const float* skip, float* out,
                                    size_t count, int a, int b, int h, int w) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t plane = size_t(h)*w, pixel = i%plane, c = (i/plane)%(a+b);
    const size_t n = i/(plane*(a+b));
    if (c < size_t(a)) {
        out[i] = low[((n*a+c)*(h/2)+(pixel/w)/2)*(w/2)+(pixel%w)/2];
    } else {
        out[i] = skip[(n*b + c-a)*plane+pixel];
    }
}

__global__ void mask_from_logits(const float* in, uint8_t* out, size_t count) {
    size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < count) out[i] = (1.0f / (1.0f + expf(-in[i]))) > 0.50f;
    return;
}

constexpr int threads = 256;
static unsigned blocks(size_t count) { return unsigned((count+threads-1)/threads); }

struct Batch {
    int n;
    float *arena;
    size_t capacity, used = 0;
    const float *packed;
    size_t weight_count, weight_at = 0;
    bool fuse_relu;

    size_t elements(int c, int h, int w) const { return size_t(n)*c*h*w; }
    float* allocate(size_t count) {
        if (count > capacity-used) throw std::runtime_error("Activation buffer too small");
        float* result = arena+used;
        used += count;
        return result;
    }
    float* conv(const float* x, int ci, int co, int h, int w, int k, bool relu = true) {
        size_t nk = size_t(ci)*co*k*k;
        if (nk+co > weight_count-weight_at) throw std::runtime_error("Weight buffer too small");
        const float* weights = packed+weight_at;
        const float* bias = weights+nk;
        weight_at += nk+co;
        size_t count = elements(co,h,w);
        float* out = allocate(count);
        check(hipError_t(launch_conv2d_hip(x,weights,bias,out,ci,h,w,co,k,k,k/2,k/2,count,0,relu&&fuse_relu)));
        if (relu && !fuse_relu) {
            hipLaunchKernelGGL(relu_in_place,dim3(blocks(count)),dim3(threads),0,0,out,count);
            check(hipGetLastError());
        }
        return out;
    }
    float* pair(const float* x, int ci, int co, int h, int w) {
        auto first = conv(x,ci,co,h,w,3);
        return conv(first,co,co,h,w,3);
    }
    float* pool(const float* x, int c, int h, int w) {
        size_t count = elements(c,h/2,w/2);
        float* out = allocate(count);
        hipLaunchKernelGGL(pool2,dim3(blocks(count)),dim3(threads),0,0,x,out,count,h,w);
        check(hipGetLastError());
        return out;
    }
    float* upcat(const float* low, const float* skip, int a, int b, int h, int w) {
        size_t count=elements(a+b,h,w);
        float* out=allocate(count);
        hipLaunchKernelGGL(upsample_and_concat,dim3(blocks(count)),dim3(threads),0,0,low,skip,out,count,a,b,h,w);
        check(hipGetLastError());
        return out;
    }
};

extern "C" const char* run_unet(const float* images, uint8_t* masks, const float* weights,
                                size_t weight_count, int n, int h, int w, int device,
                                int batch_size, int fuse_relu) {
    try {
        if (n<=0 || h<8 || w<8 || h%8 || w%8 || batch_size<=0)
            throw std::runtime_error("Expected nonempty NHW input with H/W divisible by eight");
        check(hipSetDevice(device));
        const size_t plane = size_t(h)*w;
        const size_t max_pixels = size_t(std::min(n,batch_size))*plane;
        constexpr size_t activation_planes = 209;
        DeviceBuffer<float> packed(weight_count), arena(max_pixels*activation_planes);
        DeviceBuffer<uint8_t> mask(max_pixels);
        check(hipMemcpy(packed.data,weights,weight_count*sizeof(float),hipMemcpyHostToDevice));
        for (int offset=0;offset<n;offset+=batch_size) {
            int count=std::min(n-offset,batch_size);
            size_t pixels=size_t(count)*plane;
            Batch b{count,arena.data,max_pixels*activation_planes,0,packed.data,weight_count,0,fuse_relu!=0};
            float* x=b.allocate(pixels);
            check(hipMemcpy(x,images+size_t(offset)*plane,pixels*sizeof(float),hipMemcpyHostToDevice));
            auto c1=b.pair(x,1,16,h,w);
            auto c2=b.pair(b.pool(c1,16,h,w),16,32,h/2,w/2);
            auto c3=b.pair(b.pool(c2,32,h/2,w/2),32,64,h/4,w/4);
            auto c4=b.pair(b.pool(c3,64,h/4,w/4),64,128,h/8,w/8);
            auto c5=b.pair(b.upcat(c4,c3,128,64,h/4,w/4),192,64,h/4,w/4);
            auto c6=b.pair(b.upcat(c5,c2,64,32,h/2,w/2),96,32,h/2,w/2);
            auto c7=b.pair(b.upcat(c6,c1,32,16,h,w),48,16,h,w);
            auto logits=b.conv(c7,16,1,h,w,1,false);
            if (b.weight_at != weight_count) throw std::runtime_error("Unexpected weight count");
            hipLaunchKernelGGL(mask_from_logits,dim3(blocks(pixels)),dim3(threads),0,0,logits,mask.data,pixels);
            check(hipGetLastError());
            check(hipMemcpy(masks+size_t(offset)*plane,mask.data,pixels,hipMemcpyDeviceToHost));
        }
        return nullptr;
    } catch (const std::exception& error) {
        static thread_local std::string message;
        message=error.what();
        return message.c_str();
    }
}
