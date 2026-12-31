// 02_bandwidth.metal — Step 2: measuring how fast the GPU can stream memory
//
// Running a large language model reads most of its weights from memory for every token,
// so memory speed often matters more than arithmetic speed. Here we measure both:
//   - `stream_copy_f4`: read + write streaming (`out[i] = in[i]`) using 128-bit float4 loads
//   - `stream_read_f4_x4`: read-only streaming (like reading weights), where each thread adds up
//     4 float4 values (64 bytes) and each group of 32 threads writes one float back.

#include <metal_stdlib>
using namespace metal;

kernel void stream_copy_f4(
    device const float4* src [[buffer(0)]],
    device       float4* dst [[buffer(1)]],
    constant     uint&   n4  [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n4) {
        dst[tid] = src[tid];
    }
}

kernel void stream_read_f4_x4(
    device const float4* src      [[buffer(0)]],
    device       float*  partials [[buffer(1)]],
    constant     uint&   n4       [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    // Each thread reads 4 consecutive float4 vectors (64 bytes) to maximize read throughput.
    uint base = tid * 4u;
    float4 acc = float4(0.0f);
    if (base + 3u < n4) {
        acc += src[base + 0u];
        acc += src[base + 1u];
        acc += src[base + 2u];
        acc += src[base + 3u];
    } else {
        for (uint k = 0; k < 4u && (base + k) < n4; ++k) {
            acc += src[base + k];
        }
    }
    // Add up across the 32-thread SIMD group so only 1 float per 32 threads is written back.
    float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if ((tid & 31u) == 0u) {
        partials[tid >> 5] = s;
    }
}
