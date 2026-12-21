#include <cstdint>
extern "C" void* unet_create_packed(const float*);
extern "C" int unet_forward_ee(void*,const float*,uint8_t*,int64_t,float,float);
extern "C" void unet_destroy(void*);
#include "exit_config.inc"
#include <dlfcn.h>
namespace {
constexpr int kLayers = 15;
constexpr int kMaxBatch = 100;
constexpr int kH = 128;
constexpr int kW = 128;

const int kCI[kLayers] = {1, 16, 16, 32, 32, 64, 64, 112, 192, 64, 96, 32, 48, 16, 16};
const int kCO[kLayers] = {16, 16, 32, 32, 64, 64, 112, 128, 64, 64, 32, 32, 16, 16, 1};
const int kK[kLayers] = {3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 1};

}
// C++ host: read .npy input, normalize, run UNet, write uint8 .npy.
// Included at the end of unet_np.hip so it can call unet_create/forward/destroy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <sched.h>
#include <string>
#include <vector>

namespace {

bool read_npy_f32(const char* path, std::vector<size_t>& shape,
                  std::unique_ptr<float[]>& data, std::string& error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "cannot open input"; return false; }
    char magic[6];
    f.read(magic, 6);
    if (f.gcount() != 6 || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        error = "not a npy file"; return false;
    }
    unsigned char ver[2];
    f.read(reinterpret_cast<char*>(ver), 2);
    if (!f) { error = "truncated npy version"; return false; }
    uint32_t header_len = 0;
    if (ver[0] == 1) {
        uint16_t h = 0;
        f.read(reinterpret_cast<char*>(&h), 2);
        header_len = h;
    } else if (ver[0] == 2 || ver[0] == 3) {
        f.read(reinterpret_cast<char*>(&header_len), 4);
    } else {
        error = "unsupported npy version"; return false;
    }
    if (header_len == 0 || header_len > 100000) { error = "bad npy header"; return false; }
    std::string header(header_len, '\0');
    f.read(&header[0], header_len);
    if (!f) { error = "truncated npy header"; return false; }

    const bool is_f4 = header.find("'<f4'") != std::string::npos ||
                       header.find("\"<f4\"") != std::string::npos ||
                       header.find("'|f4'") != std::string::npos;
    if (!is_f4) { error = "input must be float32"; return false; }
    if (header.find("'fortran_order': True") != std::string::npos ||
        header.find("\"fortran_order\": True") != std::string::npos) {
        error = "fortran order unsupported"; return false;
    }

    size_t pos = header.find("'shape': (");
    if (pos == std::string::npos) pos = header.find("\"shape\": (");
    if (pos == std::string::npos) { error = "no shape"; return false; }
    pos = header.find('(', pos);
    if (pos == std::string::npos) { error = "no shape paren"; return false; }
    const char* p = header.c_str() + pos + 1;
    while (*p) {
        while (*p == ' ' || *p == ',') ++p;
        if (*p == ')') break;
        char* end = nullptr;
        unsigned long long v = std::strtoull(p, &end, 10);
        if (end == p) break;
        shape.push_back(static_cast<size_t>(v));
        p = end;
    }
    if (shape.size() != 3) { error = "expected NHW input"; return false; }
    size_t count = 1;
    for (size_t v : shape) count *= v;
    if (count == 0 || count > (1ull << 31)) { error = "bad input size"; return false; }

    const std::streamoff data_offset =
        static_cast<std::streamoff>(6 + 2 + (ver[0] == 1 ? 2 : 4) + header_len);
    f.seekg(data_offset, std::ios::beg);
    data.reset(new float[count]);
    f.read(reinterpret_cast<char*>(data.get()),
           static_cast<std::streamsize>(count * sizeof(float)));
    if (!f) { error = "truncated input data"; return false; }
    return true;
}

bool write_npy_u8(const char* path, const uint8_t* data,
                  size_t n, size_t h, size_t w, std::string& error) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { error = "cannot open output"; return false; }
    std::string header = "{'descr': '|u1', 'fortran_order': False, 'shape': (" +
                         std::to_string(n) + ", " + std::to_string(h) + ", " +
                         std::to_string(w) + "), }";
    // NPY requires 10 + header_len to be a multiple of 64.
    size_t total = 10 + header.size() + 1;
    size_t pad = (64 - (total % 64)) % 64;
    header.append(pad, ' ');
    header.push_back('\n');
    const uint16_t hlen = static_cast<uint16_t>(header.size());
    const char magic[6] = {'\x93', 'N', 'U', 'M', 'P', 'Y'};
    f.write(magic, 6);
    const unsigned char ver[2] = {1, 0};
    f.write(reinterpret_cast<const char*>(ver), 2);
    f.write(reinterpret_cast<const char*>(&hlen), 2);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(n * h * w));
    if (!f) { error = "write failed"; return false; }
    return true;
}

bool load_weights_bin(const char* path, std::vector<float>& buffer,
                      const float* wp[kLayers], const float* bp[kLayers],
                      std::string& error) {
    size_t total = 0;
    for (int i = 0; i < kLayers; ++i) {
        total += static_cast<size_t>(kCO[i]) * kCI[i] * kK[i] * kK[i];
        total += static_cast<size_t>(kCO[i]);
    }
    buffer.resize(total);
    std::ifstream f(path, std::ios::binary);
    if (!f) { error = "cannot open weights"; return false; }
    f.read(reinterpret_cast<char*>(buffer.data()),
           static_cast<std::streamsize>(total * sizeof(float)));
    if (!f) { error = "truncated weights"; return false; }
    size_t off = 0;
    for (int i = 0; i < kLayers; ++i) {
        wp[i] = buffer.data() + off;
        off += static_cast<size_t>(kCO[i]) * kCI[i] * kK[i] * kK[i];
        bp[i] = buffer.data() + off;
        off += static_cast<size_t>(kCO[i]);
    }
    return true;
}

}  // namespace

namespace {

// If the node has reached a thread limit, keep working on the caller thread.
template <typename F>
auto launch_input(F work) -> std::future<decltype(work())> {
    try {
        return std::async(std::launch::async, work);
    } catch (const std::system_error&) {
        return std::async(std::launch::deferred, work);
    }
}

unsigned input_threads(unsigned cap) {
    cpu_set_t permitted;
    if (sched_getaffinity(0, sizeof(permitted), &permitted) != 0) return 1;
    return std::min(cap, static_cast<unsigned>(std::max(1, CPU_COUNT(&permitted) - 1)));
}

int normalize_range(float* input, size_t image, size_t first, size_t end) {
    for (size_t b = first; b < end; ++b) {
        float* values = input + b * image;
        double sum = 0.0;
        for (size_t i = 0; i < image; ++i) {
            if (!std::isfinite(values[i])) return 16;
            sum += double(values[i]);
        }
        const double mean = sum / double(image);
        double square = 0.0;
        for (size_t i = 0; i < image; ++i) {
            const double d = double(values[i]) - mean;
            square += d * d;
        }
        const double sd = std::sqrt(square / double(image));
        if (sd == 0.0) {
            std::fill(values, values + image, 0.f);
        } else {
            for (size_t i = 0; i < image; ++i) {
                values[i] = float((double(values[i]) - mean) / sd);
            }
        }
    }
    return 0;
}

int read_and_normalize(const char* path, std::vector<size_t>& shape,
                       std::unique_ptr<float[]>& input, unsigned threads) {
    std::string error;
    if (!read_npy_f32(path, shape, input, error)) {
        std::fprintf(stderr, "run_inference: %s\n", error.c_str());
        return 10;
    }
    const size_t n = shape[0], h = shape[1], w = shape[2];
    if (n == 0 || h != static_cast<size_t>(kH) || w != static_cast<size_t>(kW)) {
        std::fprintf(stderr, "run_inference: unexpected input shape (%zu,%zu,%zu)\n", n, h, w);
        return 11;
    }
    size_t count = std::min(static_cast<size_t>(threads), n);
    auto chunk = [&](size_t part) {
        return normalize_range(input.get(), h * w, n * part / count, n * (part + 1) / count);
    };
    std::vector<std::future<int>> workers;
    for (size_t p = 1; p < count; ++p) {
        workers.emplace_back(launch_input([&, p]() { return chunk(p); }));
    }
    int status = chunk(0);
    for (auto& worker : workers) status |= worker.get();
    return status;
}

}  // namespace

#include "stream.inc"

#include <condition_variable>
#include <thread>
class OutputWorker {
    std::mutex mutex;
    std::condition_variable ready;
    bool stopping=false;
    std::packaged_task<bool()> pending;
    std::thread worker;
public:
    template<class F> static std::thread start(F task) {
        try { return std::thread(std::move(task)); }
        catch(const std::system_error&) { return std::thread(); }
    }
    OutputWorker():worker(start([this](){
        for(;;){
            std::packaged_task<bool()> task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                ready.wait(lock,[this](){return stopping || pending.valid();});
                if(stopping && !pending.valid())return;
                task=std::move(pending);
            }
            task();
        }
    })) {}
    ~OutputWorker(){
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
        ready.notify_one();
        if(worker.joinable())worker.join();
    }
    template<class F> std::future<bool> submit(F task){
        std::packaged_task<bool()> work(std::move(task));
        auto result=work.get_future();
        if(!worker.joinable()){work();return result;}
        {std::lock_guard<std::mutex> lock(mutex);pending=std::move(work);}
        ready.notify_one();
        return result;
    }
};

extern "C" int run_inference(const char* input_path, const char* output_path,
                             const char* weights_path, const char* module_path) {
#ifdef PRA_PROFILE
    const auto prof_t0 = std::chrono::steady_clock::now();
    auto stamp = [&](const char* tag) {
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[profile] %-12s %.4f s\n", tag,
                     std::chrono::duration<double>(now - prof_t0).count());
    };
#endif
    std::vector<size_t> shape;
    std::unique_ptr<float[]> input;
    std::string error;
    const unsigned threads = input_threads(3);
    auto prepared = launch_input([&]() {
        return read_and_normalize(input_path, shape, input, threads);
    });
    std::vector<float> weight_buf;
    const float* wp[kLayers];
    const float* bp[kLayers];
    if (!load_weights_bin(weights_path, weight_buf, wp, bp, error)) {
        std::fprintf(stderr, "run_inference: %s\n", error.c_str());
        return 12;
    }
#ifdef PRA_PROFILE
    stamp("weights");
#endif


    void* handle = unet_create_packed(weight_buf.data());
    if (handle == nullptr) {
        std::fprintf(stderr, "run_inference: unet_create failed\n");
        return 13;
    }
#ifdef PRA_PROFILE
    stamp("create");
#endif

    const int prep_status = prepared.get();
    if (prep_status != 0) { unet_destroy(handle); return prep_status; }
    const size_t n = shape[0], h = shape[1], w = shape[2];
    std::unique_ptr<uint8_t[]> output(new uint8_t[n * h * w]);
    MaskOutput sink;
    if(!sink.open(output_path,n,h,w)){unet_destroy(handle);return 15;}
    OutputWorker writer;
    std::future<bool> previous;
    const float threshold_logit = 0.0f;
    const size_t image = h * w;
    int status = 0;
    for (size_t offset = 0; offset < n; offset += static_cast<size_t>(kMaxBatch)) {
        const size_t bn = std::min(static_cast<size_t>(kMaxBatch), n - offset);
        status = unet_forward_ee(handle, input.get() + offset * image,
                                    output.get() + offset * image,
                                    static_cast<int64_t>(bn), threshold_logit,exit_cutoff);
        if (status != 0) break;
        if(previous.valid() && !previous.get()){status=15;break;}
        previous=writer.submit([&sink,&output,offset,bn,image](){
            return sink.append(output.get()+offset*image,bn*image);
        });
#ifdef PRA_PROFILE
        stamp("after-fwd");
#endif
    }
#ifdef PRA_PROFILE
    stamp("forward");
#endif
    unet_destroy(handle);
#ifdef PRA_PROFILE
    stamp("destroy");
#endif
    if(previous.valid() && !previous.get())return 15;
    if (status != 0) {
        std::fprintf(stderr, "run_inference: unet_forward_ee failed: %d\n", status);
        return 14;
    }
    if (!sink.finish(output_path)) {
        std::fprintf(stderr, "run_inference: %s\n", error.c_str());
        return 15;
    }
#ifdef PRA_PROFILE
    stamp("save");
#endif
    return 0;
}
