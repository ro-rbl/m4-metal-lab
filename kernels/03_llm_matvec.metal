// 03_llm_matvec.metal — Step 3: matrix-vector multiply, the core operation of a language model
//
// Generating a token runs many matrix-vector multiplies `y = W * x`:
//   - W has shape [rows, cols] (4096 x 4096 and 14336 x 4096 here, as in a typical 8B model)
//   - x is a single activation vector of length [cols]
//
// Three kernels, each building on the one before:
//   1. `fp16_matvec_naive` : 1 thread loops over all 4096 columns of 1 row.
//   2. `fp16_matvec_simd`  : 32 threads (1 SIMD group) share each row, reading `half4` chunks
//                            and adding their partial sums with `simd_sum`.
//   3. `q4_matvec_simd`    : the same idea with packed 4-bit weights. Every 32 weights take
//                            18 bytes (1 fp16 scale + 16 bytes holding two 4-bit integers each)
//                            instead of 64 bytes of fp16, so 3.56x less data is read from memory.
//                            Each thread unpacks the weights as it reads them.

#include <metal_stdlib>
using namespace metal;

struct MatVecParams {
    uint rows;
    uint cols;
};

// 1. Naive fp16 matvec: 1 thread per output row.
kernel void fp16_matvec_naive(
    device const half*        W      [[buffer(0)]],
    device const float*       x      [[buffer(1)]],
    device       float*       y      [[buffer(2)]],
    constant     MatVecParams& p     [[buffer(3)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= p.rows) return;
    device const half* w_row = W + size_t(row) * p.cols;
    float acc = 0.0f;
    for (uint c = 0; c < p.cols; ++c) {
        acc += float(w_row[c]) * x[c];
    }
    y[row] = acc;
}

// 2. Fast fp16 matvec: 1 SIMD group (32 threads) cooperates per row using 64-bit `half4` loads.
//    Each threadgroup has 4 SIMD groups (128 threads total) -> computes 4 rows per threadgroup.
kernel void fp16_matvec_simd(
    device const half4*       W4     [[buffer(0)]],
    device const float4*      x4     [[buffer(1)]],
    device       float*       y      [[buffer(2)]],
    constant     MatVecParams& p     [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    uint cols4 = p.cols >> 2;
    device const half4* w_row = W4 + size_t(row) * cols4;

    float4 acc4 = float4(0.0f);
    for (uint c = lane; c < cols4; c += 32u) {
        acc4 += float4(w_row[c]) * x4[c];
    }
    float row_sum = simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
    if (lane == 0u) {
        y[row] = row_sum;
    }
}

// 4-bit block modeled on llama.cpp's Q4_0 (18 bytes per 32 weights = 4.5 bits/weight).
// The size and the idea are the same, but the details are simplified: this code stores
// neighboring weights in one byte and picks the scale as max(|w|) / 7. llama.cpp pairs
// weight k with weight k + 16 and picks the scale differently, so blocks from a GGUF file
// will not work here.
//   - scale: fp16 scale factor
//   - qs[16]: 16 bytes, each storing 2 signed 4-bit weights biased by +8:
//             w_even = (int(qs[k] & 0x0F) - 8) * scale
//             w_odd  = (int(qs[k] >> 4)   - 8) * scale
struct BlockQ4_0 {
    half  scale;
    uchar qs[16];
};

// 3. Packed 4-bit matvec that unpacks the weights as it reads them.
//    Each SIMD group (32 threads) computes 1 row; each lane processes whole 32-weight blocks.
kernel void q4_matvec_simd(
    device const BlockQ4_0*   W_q4   [[buffer(0)]],
    device const float*       x      [[buffer(1)]],
    device       float*       y      [[buffer(2)]],
    constant     MatVecParams& p     [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]]
) {
    uint row = tg_id * 4u + simd_id;
    if (row >= p.rows) return;

    uint blocks_per_row = p.cols >> 5;  // cols / 32
    device const BlockQ4_0* row_blocks = W_q4 + size_t(row) * blocks_per_row;

    float acc = 0.0f;
    for (uint b = lane; b < blocks_per_row; b += 32u) {
        BlockQ4_0 blk = row_blocks[b];
        float scale = float(blk.scale);
        device const float* xb = x + (b << 5);

        float blk_acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 16u; ++k) {
            uchar packed = blk.qs[k];
            float w0 = float(int(packed & 0x0Fu) - 8);
            float w1 = float(int(packed >> 4u)   - 8);
            blk_acc += w0 * xb[2u * k] + w1 * xb[2u * k + 1u];
        }
        acc += blk_acc * scale;
    }

    float row_sum = simd_sum(acc);
    if (lane == 0u) {
        y[row] = row_sum;
    }
}
