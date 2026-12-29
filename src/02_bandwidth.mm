// 02_bandwidth.mm — Step 2: Live M4 Memory Bandwidth & Cache-Cliff Profiler.
//
// Sweeps working-set sizes from 4 MB (fits in Apple M4's System Level Cache!)
// up to 256 MB (pure unified DRAM bandwidth) so you can literally see the
// cache-to-DRAM speed cliff and measure % of Apple M4's 120 GB/s theoretical ceiling.

#include "metal_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string shader_path = (argc > 1) ? argv[1] : "kernels/02_bandwidth.metal";
        const double M4_THEORETICAL_GBPS = 120.0;

        MetalContext ctx = MetalContext::create();
        id<MTLComputePipelineState> pso_copy = ctx.load_kernel(shader_path, "stream_copy_f4");
        id<MTLComputePipelineState> pso_read = ctx.load_kernel(shader_path, "stream_read_f4_x4");

        // Total buffer size for read-only sweep (MB), and half-size per buffer for copy (read + write = total MB)
        const std::vector<uint32_t> sizes_mb = {4, 8, 16, 32, 64, 128, 256};

        std::printf("=== Step 2: Apple M4 Unified-Memory Bandwidth & Cache Cliff ===\n");
        std::printf("Device: %s  (Theoretical DRAM ceiling: %.0f GB/s)\n\n",
                    [[ctx.device name] UTF8String], M4_THEORETICAL_GBPS);
        std::printf("%-10s | %-18s | %-18s | %-12s\n",
                    "Size (MB)", "Read-Only (GB/s)", "Copy R+W (GB/s)", "% of 120GB/s");
        std::printf("-----------+--------------------+--------------------+-------------\n");

        std::string json_points = "[";
        bool all_ok = true;

        for (size_t idx = 0; idx < sizes_mb.size(); ++idx) {
            uint32_t mb = sizes_mb[idx];
            size_t total_bytes = size_t(mb) * 1024ull * 1024ull;
            uint32_t n4_read = uint32_t(total_bytes / 16ull);
            uint32_t threads_read = (n4_read + 3u) / 4u;
            uint32_t num_partials = (threads_read + 31u) / 32u;

            id<MTLBuffer> buf_src = ctx.alloc_shared(total_bytes);
            id<MTLBuffer> buf_partials = ctx.alloc_shared(size_t(num_partials) * sizeof(float));

            // Fill with 1.0f so the expected sum is exact and easy to verify!
            float* src_ptr = reinterpret_cast<float*>(buf_src.contents);
            size_t num_floats = total_bytes / sizeof(float);
            for (size_t i = 0; i < num_floats; ++i) src_ptr[i] = 1.0f;

            auto run_read = [&]() -> double {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_read];
                [enc setBuffer:buf_src offset:0 atIndex:0];
                [enc setBuffer:buf_partials offset:0 atIndex:1];
                [enc setBytes:&n4_read length:sizeof(n4_read) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(threads_read, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                double t0 = now_ms();
                [cb commit];
                [cb waitUntilCompleted];
                double wall_ms = now_ms() - t0;
                double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                return (gpu_ms > 0.0) ? gpu_ms : wall_ms;
            };

            run_read();
            run_read();
            std::vector<double> r_times;
            for (int r = 0; r < 11; ++r) r_times.push_back(run_read());
            std::sort(r_times.begin(), r_times.end());
            double read_ms = r_times[r_times.size() / 2];
            double read_gbps = (double(total_bytes) / 1e9) / (read_ms / 1000.0);

            // Verify partial sum matches exact element count!
            const float* part_ptr = reinterpret_cast<const float*>(buf_partials.contents);
            double total_sum = 0.0;
            for (uint32_t p = 0; p < num_partials; ++p) total_sum += double(part_ptr[p]);
            double expected = double(num_floats);
            if (std::fabs(total_sum - expected) > expected * 1e-5) {
                std::fprintf(stderr, "ERROR: Read sum mismatch at %u MB: got %.1f expected %.1f\n",
                             mb, total_sum, expected);
                all_ok = false;
            }

            // Copy benchmark (half MB src + half MB dst = total_bytes moved)
            size_t half_bytes = total_bytes / 2ull;
            uint32_t n4_copy = uint32_t(half_bytes / 16ull);
            id<MTLBuffer> buf_csrc = ctx.alloc_shared(half_bytes);
            id<MTLBuffer> buf_cdst = ctx.alloc_shared(half_bytes);
            float* csrc_ptr = reinterpret_cast<float*>(buf_csrc.contents);
            for (size_t i = 0; i < half_bytes / sizeof(float); ++i) csrc_ptr[i] = float(i & 255u);

            auto run_copy = [&]() -> double {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso_copy];
                [enc setBuffer:buf_csrc offset:0 atIndex:0];
                [enc setBuffer:buf_cdst offset:0 atIndex:1];
                [enc setBytes:&n4_copy length:sizeof(n4_copy) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(n4_copy, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                double t0 = now_ms();
                [cb commit];
                [cb waitUntilCompleted];
                double wall_ms = now_ms() - t0;
                double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                return (gpu_ms > 0.0) ? gpu_ms : wall_ms;
            };

            run_copy();
            run_copy();
            std::vector<double> c_times;
            for (int r = 0; r < 11; ++r) c_times.push_back(run_copy());
            std::sort(c_times.begin(), c_times.end());
            double copy_ms = c_times[c_times.size() / 2];
            double copy_gbps = (double(total_bytes) / 1e9) / (copy_ms / 1000.0);

            double pct = (read_gbps / M4_THEORETICAL_GBPS) * 100.0;
            std::printf("%6u MB  | %7.1f GB/s (%5.2fms) | %7.1f GB/s (%5.2fms) | %6.1f%%\n",
                        mb, read_gbps, read_ms, copy_gbps, copy_ms, pct);

            if (idx > 0) json_points += ",";
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "{\"mb\":%u,\"read_gbps\":%.2f,\"read_ms\":%.4f,\"copy_gbps\":%.2f,\"copy_ms\":%.4f}",
                          mb, read_gbps, read_ms, copy_gbps, copy_ms);
            json_points += buf;
        }
        json_points += "]";

        std::printf("\nVerification: %s\n", all_ok ? "ALL SUMS EXACT" : "MISMATCH");
        std::printf("JSON: {\"step\":\"02_bandwidth\",\"device\":\"%s\",\"theoretical_gbps\":%.1f,\"points\":%s}\n",
                    [[ctx.device name] UTF8String], M4_THEORETICAL_GBPS, json_points.c_str());
        return all_ok ? 0 : 1;
    }
}
