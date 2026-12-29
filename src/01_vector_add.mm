// 01_vector_add.mm — Step 1: C++ CPU (-O3) vs Naive Metal GPU vs Vectorized float4 Metal GPU.
//
// Adds two 10,000,000-element float32 arrays (120 MB total memory traffic),
// verifies exact bit-for-bit equality against the CPU reference, and demonstrates why
// 128-bit vectorized loads (`float4`) matter on Apple M4 silicon.

#include "metal_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

static void cpu_vector_add(const float* a, const float* b, float* out, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = (argc > 1) ? argv[1] : "kernels/01_vector_add.metal";
        const uint32_t N = 10'000'000;  // Divisible by 4; 40 MB per array
        const uint32_t N4 = N / 4;
        const size_t bytes = size_t(N) * sizeof(float);
        const double total_gb = (3.0 * double(bytes)) / 1e9;  // Read A + Read B + Write Out

        MetalContext ctx = MetalContext::create();
        id<MTLComputePipelineState> pso_f32 = ctx.load_kernel(shader_path, "vector_add_f32");
        id<MTLComputePipelineState> pso_f4 = ctx.load_kernel(shader_path, "vector_add_f4");

        id<MTLBuffer> buf_a = ctx.alloc_shared(bytes);
        id<MTLBuffer> buf_b = ctx.alloc_shared(bytes);
        id<MTLBuffer> buf_out_f32 = ctx.alloc_shared(bytes);
        id<MTLBuffer> buf_out_f4 = ctx.alloc_shared(bytes);

        float* a = reinterpret_cast<float*>(buf_a.contents);
        float* b = reinterpret_cast<float*>(buf_b.contents);
        float* out_f32 = reinterpret_cast<float*>(buf_out_f32.contents);
        float* out_f4 = reinterpret_cast<float*>(buf_out_f4.contents);

        for (uint32_t i = 0; i < N; ++i) {
            a[i] = float((i * 17u) % 1000u) * 0.01f;
            b[i] = float((i * 31u) % 1000u) * 0.01f;
        }

        // --- 1. Compiled C++ CPU baseline (-O3, single core) ---
        std::vector<float> cpu_out(N, 0.0f);
        cpu_vector_add(a, b, cpu_out.data(), N);

        const int runs = 15;
        std::vector<double> cpu_times;
        for (int r = 0; r < runs; ++r) {
            double t0 = now_ms();
            cpu_vector_add(a, b, cpu_out.data(), N);
            cpu_times.push_back(now_ms() - t0);
        }
        std::sort(cpu_times.begin(), cpu_times.end());
        double cpu_ms = cpu_times[runs / 2];

        auto bench_gpu = [&](id<MTLComputePipelineState> pso,
                             id<MTLBuffer> out_buf,
                             uint32_t count) -> double {
            auto once = [&]() -> double {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_a offset:0 atIndex:0];
                [enc setBuffer:buf_b offset:0 atIndex:1];
                [enc setBuffer:out_buf offset:0 atIndex:2];
                [enc setBytes:&count length:sizeof(count) atIndex:3];

                NSUInteger tg_size = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
                [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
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
            for (int r = 0; r < runs; ++r) ts.push_back(once());
            std::sort(ts.begin(), ts.end());
            return ts[runs / 2];
        };

        double gpu_f32_ms = bench_gpu(pso_f32, buf_out_f32, N);
        double gpu_f4_ms = bench_gpu(pso_f4, buf_out_f4, N4);

        float err_f32 = 0.0f, err_f4 = 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            err_f32 = std::max(err_f32, std::fabs(cpu_out[i] - out_f32[i]));
            err_f4 = std::max(err_f4, std::fabs(cpu_out[i] - out_f4[i]));
        }

        double cpu_gbps = total_gb / (cpu_ms / 1000.0);
        double f32_gbps = total_gb / (gpu_f32_ms / 1000.0);
        double f4_gbps = total_gb / (gpu_f4_ms / 1000.0);

        std::printf("=== Step 1: Hello Silicon — 10,000,000 Float32 Vector Add ===\n");
        std::printf("Device            : %s\n", [[ctx.device name] UTF8String]);
        std::printf("Traffic           : %.1f MB (read A + read B + write Out)\n", total_gb * 1000.0);
        std::printf("C++ CPU (-O3)     : %.3f ms  (%5.1f GB/s)\n", cpu_ms, cpu_gbps);
        std::printf("Metal naive float : %.3f ms  (%5.1f GB/s)  [%.2fx vs CPU, err=%.6g]\n",
                    gpu_f32_ms, f32_gbps, cpu_ms / gpu_f32_ms, err_f32);
        std::printf("Metal float4 (4x) : %.3f ms  (%5.1f GB/s)  [%.2fx vs CPU, err=%.6g]\n",
                    gpu_f4_ms, f4_gbps, cpu_ms / gpu_f4_ms, err_f4);

        std::printf("JSON: {\"step\":\"01_vector_add\",\"device\":\"%s\",\"n\":%u,"
                    "\"cpu_ms\":%.4f,\"cpu_gbps\":%.2f,"
                    "\"gpu_f32_ms\":%.4f,\"gpu_f32_gbps\":%.2f,"
                    "\"gpu_f4_ms\":%.4f,\"gpu_f4_gbps\":%.2f,"
                    "\"max_abs_err_f32\":%.6g,\"max_abs_err_f4\":%.6g}\n",
                    [[ctx.device name] UTF8String], N,
                    cpu_ms, cpu_gbps,
                    gpu_f32_ms, f32_gbps,
                    gpu_f4_ms, f4_gbps,
                    err_f32, err_f4);

        return (err_f32 == 0.0f && err_f4 == 0.0f) ? 0 : 1;
    }
}
