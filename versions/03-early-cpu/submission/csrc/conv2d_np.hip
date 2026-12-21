// NumPy-facing C ABI for the existing FP32 HIP convolution kernel.
// This file intentionally has no PyTorch dependency.
#include "conv2d.hip"

#include <cstddef>
#include <cstdint>

extern "C" int conv2d_np_forward(const float* input, const float* weight,
                                 const float* bias, float* output,
                                 int64_t n, int64_t ci, int64_t h, int64_t w,
                                 int64_t co, int64_t kh, int64_t kw,
                                 int64_t ph, int64_t pw) {
    const int64_t oh = h + 2 * ph - kh + 1;
    const int64_t ow = w + 2 * pw - kw + 1;
    if (n <= 0 || ci <= 0 || h <= 0 || w <= 0 || co <= 0 || oh <= 0 || ow <= 0) {
        return 1;
    }
    if (!((kh == 1 && kw == 1) || (kh == 3 && kw == 3))) {
        return 2;
    }

    const size_t input_bytes = static_cast<size_t>(n * ci * h * w) * sizeof(float);
    const size_t weight_bytes = static_cast<size_t>(co * ci * kh * kw) * sizeof(float);
    const size_t bias_bytes = static_cast<size_t>(co) * sizeof(float);
    const size_t output_bytes = static_cast<size_t>(n * co * oh * ow) * sizeof(float);

    float* d_input = nullptr;
    float* d_weight = nullptr;
    float* d_bias = nullptr;
    float* d_output = nullptr;

    hipError_t err = hipMalloc(reinterpret_cast<void**>(&d_input), input_bytes);
    if (err != hipSuccess) return 10;
    err = hipMalloc(reinterpret_cast<void**>(&d_weight), weight_bytes);
    if (err != hipSuccess) return 11;
    err = hipMalloc(reinterpret_cast<void**>(&d_output), output_bytes);
    if (err != hipSuccess) return 12;
    if (bias != nullptr) {
        err = hipMalloc(reinterpret_cast<void**>(&d_bias), bias_bytes);
        if (err != hipSuccess) return 13;
    }

    err = hipMemcpy(d_input, input, input_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) return 20;
    err = hipMemcpy(d_weight, weight, weight_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) return 21;
    if (d_bias != nullptr) {
        err = hipMemcpy(d_bias, bias, bias_bytes, hipMemcpyHostToDevice);
        if (err != hipSuccess) return 22;
    }

    const int status = launch_conv2d_hip(
        d_input, d_weight, d_bias, d_output,
        ci, h, w, co, kh, kw, ph, pw,
        n * co * oh * ow, 0);
    if (status != 0) return 30;

    err = hipDeviceSynchronize();
    if (err != hipSuccess) return 31;
    err = hipMemcpy(output, d_output, output_bytes, hipMemcpyDeviceToHost);
    if (err != hipSuccess) return 32;

    hipFree(d_input);
    hipFree(d_weight);
    hipFree(d_bias);
    hipFree(d_output);
    return 0;
}
