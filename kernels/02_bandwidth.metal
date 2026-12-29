// 02_bandwidth.metal — Step 2: Measuring Real Apple M4 Unified-Memory Bandwidth
//
// Local LLM token generation is almost 100% memory-bandwidth bound:
// every token must stream the entire model's weights from unified RAM into the GPU.
// Here we measure both:
//   - `stream_copy_f4`: pure read+write streaming (`out[i] = in[i]`) using 128-bit float4 loads
//   - `stream_read_reduce_f4`: read-only streaming (like reading LLM weights!), where each thread
//     accumulates 8 float4 values (128 bytes) and writes one tiny partial sum so write traffic ~ 0.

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
    // Reduce across the 32-thread SIMD group so only 1 float per 32 threads is written back!
    float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if ((tid & 31u) == 0u) {
        partials[tid >> 5] = s;
    }
}
