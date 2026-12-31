// 03_llm_matvec.mm — Step 3: matrix-vector multiply with fp16 and with packed 4-bit weights.
//
// Shows how much time is saved by reading fewer bytes per weight:
//   - Uses two matrix shapes found in typical 8B language models, filled with made-up weights:
//       1) 4096  x 4096 (attention projection   :  33.6 MB fp16 vs  9.4 MB 4-bit)
//       2) 14336 x 4096 (feed-forward projection: 117.4 MB fp16 vs 33.0 MB 4-bit)
//   - Checks the fp16 kernels against the CPU result with the original fp32 weights, and the
//     4-bit kernel against the same 4-bit calculation on the CPU. The 4-bit result is also
//     compared with the fp32 result (cosine similarity) to show the rounding cost.

#include "metal_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct MatVecParams {
    uint32_t rows;
    uint32_t cols;
};

struct BlockQ4_0 {
    __fp16  scale;
    uint8_t qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be tightly packed to 18 bytes");

// SplitMix64 deterministic pseudo-random generator (fast, independent, zero deps).
static inline float det_weight(uint64_t idx) {
    uint64_t x = idx + 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    int32_t s = int32_t(uint32_t(x >> 32)) >> 16;  // [-32768, 32767]
    return (float(s) / 32768.0f) * 0.05f;          // evenly spread over [-0.05, 0.05]
}

static void quantize_row_q4(const float* src, BlockQ4_0* dst, uint32_t cols) {
    uint32_t blocks = cols / 32u;
    for (uint32_t b = 0; b < blocks; ++b) {
        const float* s = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            amax = std::max(amax, std::fabs(s[i]));
        }
        float scale = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = __fp16(scale);

        for (uint32_t k = 0; k < 16u; ++k) {
            int q0 = int(std::lround(s[2u * k] * inv_scale)) + 8;
            int q1 = int(std::lround(s[2u * k + 1u] * inv_scale)) + 8;
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);
            dst[b].qs[k] = uint8_t(q0 | (q1 << 4));
        }
    }
}

static void cpu_matvec_f32(const float* W, const float* x, float* y, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; ++r) {
        const float* wr = W + size_t(r) * cols;
        float acc = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += wr[c] * x[c];
        }
        y[r] = acc;
    }
}

static void cpu_matvec_q4_ref(const BlockQ4_0* Wq, const float* x, float* y, uint32_t rows, uint32_t cols) {
    uint32_t blocks = cols / 32u;
    for (uint32_t r = 0; r < rows; ++r) {
        const BlockQ4_0* rb = Wq + size_t(r) * blocks;
        float acc = 0.0f;
        for (uint32_t b = 0; b < blocks; ++b) {
            float scale = float(rb[b].scale);
            const float* xb = x + b * 32u;
            float bacc = 0.0f;
            for (uint32_t k = 0; k < 16u; ++k) {
                uint8_t p = rb[b].qs[k];
                bacc += float(int(p & 0x0Fu) - 8) * xb[2u * k];
                bacc += float(int(p >> 4u)   - 8) * xb[2u * k + 1u];
            }
            acc += bacc * scale;
        }
        y[r] = acc;
    }
}

static double cosine_similarity(const float* a, const float* b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        dot += double(a[i]) * double(b[i]);
        na += double(a[i]) * double(a[i]);
        nb += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static bool run_shape(const MetalContext& ctx,
                      id<MTLComputePipelineState> pso_naive,
                      id<MTLComputePipelineState> pso_fp16,
                      id<MTLComputePipelineState> pso_q4,
                      const char* label,
                      uint32_t rows,
                      uint32_t cols,
                      std::string& json_out) {
    const size_t n_weights = size_t(rows) * size_t(cols);
    const size_t fp16_bytes = n_weights * sizeof(__fp16);
    const size_t q4_blocks = n_weights / 32ull;
    const size_t q4_bytes = q4_blocks * sizeof(BlockQ4_0);
    const size_t x_bytes = size_t(cols) * sizeof(float);
    const size_t y_bytes = size_t(rows) * sizeof(float);

    std::vector<float> W_f32(n_weights);
    for (size_t i = 0; i < n_weights; ++i) W_f32[i] = det_weight(i + rows);

    id<MTLBuffer> buf_w_fp16 = ctx.alloc_shared(fp16_bytes);
    id<MTLBuffer> buf_w_q4 = ctx.alloc_shared(q4_bytes);
    id<MTLBuffer> buf_x = ctx.alloc_shared(x_bytes);
    id<MTLBuffer> buf_y_naive = ctx.alloc_shared(y_bytes);
    id<MTLBuffer> buf_y_fp16 = ctx.alloc_shared(y_bytes);
    id<MTLBuffer> buf_y_q4 = ctx.alloc_shared(y_bytes);

    __fp16* w16 = reinterpret_cast<__fp16*>(buf_w_fp16.contents);
    for (size_t i = 0; i < n_weights; ++i) w16[i] = __fp16(W_f32[i]);

    BlockQ4_0* wq4 = reinterpret_cast<BlockQ4_0*>(buf_w_q4.contents);
    for (uint32_t r = 0; r < rows; ++r) {
        quantize_row_q4(W_f32.data() + size_t(r) * cols, wq4 + size_t(r) * (cols / 32u), cols);
    }

    float* x = reinterpret_cast<float*>(buf_x.contents);
    for (uint32_t c = 0; c < cols; ++c) x[c] = std::sin(float(c) * 0.13f);

    // CPU references: one thread, plain loops, -O3. The time is a single run after a warm-up.
    std::vector<float> y_cpu_f32(rows, 0.0f);
    std::vector<float> y_cpu_q4(rows, 0.0f);
    cpu_matvec_f32(W_f32.data(), x, y_cpu_f32.data(), rows, cols);  // warm-up
    double t_cpu0 = now_ms();
    cpu_matvec_f32(W_f32.data(), x, y_cpu_f32.data(), rows, cols);
    double cpu_ms = now_ms() - t_cpu0;

    cpu_matvec_q4_ref(wq4, x, y_cpu_q4.data(), rows, cols);

    MatVecParams params{rows, cols};

    auto bench_naive = [&]() -> double {
        auto once = [&]() -> double {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_naive];
            [enc setBuffer:buf_w_fp16 offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:buf_y_naive offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            double t0 = now_ms();
            [cb commit];
            [cb waitUntilCompleted];
            double wall_ms = now_ms() - t0;
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            return (gpu_ms > 0.0) ? gpu_ms : wall_ms;
        };
        once();
        once();
        std::vector<double> ts;
        for (int r = 0; r < 15; ++r) ts.push_back(once());
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    auto bench_simd = [&](id<MTLComputePipelineState> pso,
                          id<MTLBuffer> w_buf,
                          id<MTLBuffer> y_buf) -> double {
        uint32_t num_tgs = (rows + 3u) / 4u;  // 4 SIMD groups (4 rows) per 128-thread threadgroup
        auto once = [&]() -> double {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:w_buf offset:0 atIndex:0];
            [enc setBuffer:buf_x offset:0 atIndex:1];
            [enc setBuffer:y_buf offset:0 atIndex:2];
            [enc setBytes:&params length:sizeof(params) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            double t0 = now_ms();
            [cb commit];
            [cb waitUntilCompleted];
            double wall_ms = now_ms() - t0;
            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            return (gpu_ms > 0.0) ? gpu_ms : wall_ms;
        };
        once();
        once();
        std::vector<double> ts;
        for (int r = 0; r < 15; ++r) ts.push_back(once());
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    double naive_ms = bench_naive();
    double fp16_ms = bench_simd(pso_fp16, buf_w_fp16, buf_y_fp16);
    double q4_ms = bench_simd(pso_q4, buf_w_q4, buf_y_q4);

    // Verification
    const float* y_naive = reinterpret_cast<const float*>(buf_y_naive.contents);
    const float* y_fp16 = reinterpret_cast<const float*>(buf_y_fp16.contents);
    const float* y_q4 = reinterpret_cast<const float*>(buf_y_q4.contents);

    float err_naive = max_abs_error(y_cpu_f32.data(), y_naive, rows);
    float err_fp16 = max_abs_error(y_cpu_f32.data(), y_fp16, rows);
    float err_q4_exact = max_abs_error(y_cpu_q4.data(), y_q4, rows);
    double q4_cos = cosine_similarity(y_cpu_f32.data(), y_q4, rows);

    double fp16_gbps = (double(fp16_bytes) / 1e9) / (fp16_ms / 1000.0);
    double naive_gbps = (double(fp16_bytes) / 1e9) / (naive_ms / 1000.0);
    double q4_gbps = (double(q4_bytes) / 1e9) / (q4_ms / 1000.0);

    std::printf("\n--- %s (%u x %u) ---\n", label, rows, cols);
    std::printf("Weight size       : %.1f MB (fp16)  ->  %.1f MB (4-bit, %.2fx smaller)\n",
                double(fp16_bytes) / 1e6, double(q4_bytes) / 1e6,
                double(fp16_bytes) / double(q4_bytes));
    std::printf("CPU fp32, 1 thread: %7.3f ms\n", cpu_ms);
    std::printf("Metal fp16 naive  : %7.3f ms  (%5.1f GB/s)  [%5.1fx vs CPU, err=%.4g]\n",
                naive_ms, naive_gbps, cpu_ms / naive_ms, err_naive);
    std::printf("Metal fp16 SIMD   : %7.3f ms  (%5.1f GB/s)  [%5.1fx vs CPU, err=%.4g]\n",
                fp16_ms, fp16_gbps, cpu_ms / fp16_ms, err_fp16);
    std::printf("Metal 4-bit SIMD  : %7.3f ms  (%5.1f GB/s)  [%5.1fx vs CPU, %.2fx vs fp16 SIMD]\n",
                q4_ms, q4_gbps, cpu_ms / q4_ms, fp16_ms / q4_ms);
    std::printf("4-bit check       : max difference from CPU=%.6g, cosine similarity to fp32=%.6f\n",
                err_q4_exact, q4_cos);

    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "{\"label\":\"%s\",\"rows\":%u,\"cols\":%u,"
                  "\"fp16_mb\":%.2f,\"q4_mb\":%.2f,"
                  "\"cpu_ms\":%.4f,\"naive_ms\":%.4f,\"naive_gbps\":%.2f,"
                  "\"fp16_ms\":%.4f,\"fp16_gbps\":%.2f,"
                  "\"q4_ms\":%.4f,\"q4_gbps\":%.2f,"
                  "\"q4_vs_fp16\":%.2f,\"q4_vs_cpu\":%.1f,"
                  "\"err_fp16\":%.6g,\"err_q4_exact\":%.6g,\"q4_cosine\":%.6f}",
                  label, rows, cols,
                  double(fp16_bytes) / 1e6, double(q4_bytes) / 1e6,
                  cpu_ms, naive_ms, naive_gbps,
                  fp16_ms, fp16_gbps,
                  q4_ms, q4_gbps,
                  fp16_ms / q4_ms, cpu_ms / q4_ms,
                  err_fp16, err_q4_exact, q4_cos);
    json_out = buf;

    bool ok = err_naive < 0.05f && err_fp16 < 0.05f && err_q4_exact < 1e-3f && q4_cos > 0.99;
    if (!ok) std::fprintf(stderr, "ERROR: a GPU result for '%s' differs too much from the CPU.\n", label);
    return ok;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = (argc > 1) ? argv[1] : "kernels/03_llm_matvec.metal";
        MetalContext ctx = MetalContext::create();
        id<MTLComputePipelineState> pso_naive = ctx.load_kernel(shader_path, "fp16_matvec_naive", 64);
        id<MTLComputePipelineState> pso_fp16 = ctx.load_kernel(shader_path, "fp16_matvec_simd", 128);
        id<MTLComputePipelineState> pso_q4 = ctx.load_kernel(shader_path, "q4_matvec_simd", 128);

        std::printf("=== Step 3: Matrix-vector multiply, fp16 vs 4-bit, on %s ===\n",
                    [[ctx.device name] UTF8String]);

        std::string j1, j2;
        bool ok1 = run_shape(ctx, pso_naive, pso_fp16, pso_q4,
                             "8B Attention Proj", 4096, 4096, j1);
        bool ok2 = run_shape(ctx, pso_naive, pso_fp16, pso_q4,
                             "8B MLP FFN Proj", 14336, 4096, j2);

        std::printf("\nJSON: {\"step\":\"03_llm_matvec\",\"device\":\"%s\",\"shapes\":[%s,%s]}\n",
                    [[ctx.device name] UTF8String], j1.c_str(), j2.c_str());

        return (ok1 && ok2) ? 0 : 1;
    }
}
