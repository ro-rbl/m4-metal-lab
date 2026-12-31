// metal_utils.h — small helper shared by the three programs.
//
// Key Apple silicon concept:
//   The CPU and GPU share the same physical memory ("unified memory"). When we
//   allocate a Metal buffer with MTLResourceStorageModeShared, the CPU can write
//   directly into `buf.contents` and the GPU can read it without a copy.

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

struct MetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    static MetalContext create() {
        MetalContext ctx;
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) {
            std::fprintf(stderr, "ERROR: No Metal GPU device found.\n");
            std::exit(1);
        }
        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            std::fprintf(stderr, "ERROR: Failed to create Metal command queue.\n");
            std::exit(1);
        }
        return ctx;
    }

    // `threads_per_group` is the threadgroup size the caller is going to use.
    id<MTLComputePipelineState> load_kernel(const std::string& metal_source_path,
                                            const std::string& fn_name,
                                            NSUInteger threads_per_group) const {
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:metal_source_path.c_str()];
        NSString* source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&err];
        if (!source) {
            std::fprintf(stderr, "ERROR: Could not read Metal shader '%s': %s\n"
                                 "Run this from the project folder, or pass the path of the .metal file.\n",
                         metal_source_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        // Compile the .metal file now, with the Metal compiler that is built into macOS.
        // This is why the project does not need full Xcode or its Metal toolchain.
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "ERROR: Metal compile error in '%s': %s\n",
                         metal_source_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        NSString* name = [NSString stringWithUTF8String:fn_name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            std::fprintf(stderr, "ERROR: Kernel function '%s' not found in '%s'.\n",
                         fn_name.c_str(), metal_source_path.c_str());
            std::exit(1);
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::fprintf(stderr, "ERROR: Pipeline creation failed for '%s': %s\n",
                         fn_name.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        // The kernels assume 32-thread SIMD groups and would give wrong answers with any other width.
        if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < threads_per_group) {
            std::fprintf(stderr, "ERROR: '%s' needs 32-thread SIMD groups and %lu threads per threadgroup, "
                                 "but this GPU (%s) offers %lu and %lu.\n",
                         fn_name.c_str(), (unsigned long)threads_per_group, [[device name] UTF8String],
                         (unsigned long)pso.threadExecutionWidth,
                         (unsigned long)pso.maxTotalThreadsPerThreadgroup);
            std::exit(1);
        }
        return pso;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) const {
        id<MTLBuffer> buf = [device newBufferWithLength:bytes
                                                options:MTLResourceStorageModeShared];
        if (!buf) {
            std::fprintf(stderr, "ERROR: Failed to allocate %zu bytes in unified memory.\n", bytes);
            std::exit(1);
        }
        return buf;
    }
};

// Largest absolute difference between two arrays. A NaN counts as an infinite error.
inline float max_abs_error(const float* expected, const float* actual, size_t n) {
    float worst = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(expected[i] - actual[i]);
        worst = std::isnan(diff) ? INFINITY : std::max(worst, diff);
        if (std::isinf(worst)) break;
    }
    return worst;
}

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}
