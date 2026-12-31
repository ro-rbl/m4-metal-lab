// 01_vector_add.metal — Step 1: add two arrays, one float or one float4 per thread
//
// The same work, split up in two ways:
//   1. `vector_add_f32` launches 1 thread per float (4 bytes).
//   2. `vector_add_f4` launches 1 thread per `float4` (16 bytes = 128 bits),
//      so it needs a quarter of the threads.
// Both must give the same answer. Which one is faster can change from run to run.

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
