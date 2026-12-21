// Project low-resolution context to each of the four subpixels, add the
// full-resolution encoder response for that phase, then emit a binary mask.
__global__ void phase_head(const float* low, const float* skip, const float* weight,
                           const float* bias, uint8_t* mask, int64_t count,
                           float threshold) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int pos = i % (128 * 128);
        const int x = pos % 128, y = pos / 128, phase = (y % 2) * 2 + x % 2;
        const int b = i / (128 * 128);
        const float* coarse = low + b * 32 * 4096 + (y / 2) * 64 + x / 2;
        const float* fine = skip + b * 16 * 16384 + pos;
        float z = bias[phase];
        #pragma unroll
        for (int c = 0; c < 32; ++c)
            z += coarse[c * 4096] * weight[phase * 32 + c];
        #pragma unroll
        for (int c = 0; c < 16; ++c)
            z += fine[c * 16384] * weight[128 + phase * 16 + c];
        mask[i] = z > threshold;
    }
}
