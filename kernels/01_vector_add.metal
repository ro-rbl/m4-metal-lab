// 01_vector_add.metal — Step 1: "Hello Silicon" (Naive Scalar vs Vectorized float4)
//
// Lesson #1 of GPU programming on Apple Silicon:
//   1. `vector_add_f32` launches 1 thread per float (4 bytes).
//   2. `vector_add_f4` launches 1 thread per `float4` (16 bytes = 128 bits),
//      matching the GPU's wide memory transactions and cutting thread overhead 4x!

#include <metal_stdlib>
using namespace metal;

kernel void vector_add_f32(
    device const float* a    [[buffer(0)]],
    device const float* b    [[buffer(1)]],
    device       float* out  [[buffer(2)]],
    constant     uint&  n    [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n) {
        out[tid] = a[tid] + b[tid];
    }
}

kernel void vector_add_f4(
    device const float4* a    [[buffer(0)]],
    device const float4* b    [[buffer(1)]],
    device       float4* out  [[buffer(2)]],
    constant     uint&   n4   [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < n4) {
        out[tid] = a[tid] + b[tid];
    }
}
