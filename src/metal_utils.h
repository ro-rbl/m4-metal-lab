// metal_utils.h — Tiny, readable helper for Apple Silicon Metal compute benchmarks.
//
// Key Apple Silicon concept:
//   On an M4 Mac, the CPU and GPU share the EXACT SAME physical 24 GB RAM
//   ("Unified Memory"). When we allocate a Metal buffer with
//   MTLResourceStorageModeShared, the CPU can write directly into `buf.contents`
//   and the GPU can read it immediately — ZERO slow PCIe copying!

#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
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

    id<MTLComputePipelineState> load_kernel(const std::string& metal_source_path,
                                            const std::string& fn_name) const {
        NSError* err = nil;
        NSString* path = [NSString stringWithUTF8String:metal_source_path.c_str()];
        NSString* source = [NSString stringWithContentsOfFile:path
                                                     encoding:NSUTF8StringEncoding
                                                        error:&err];
        if (!source) {
            std::fprintf(stderr, "ERROR: Could not read Metal shader '%s': %s\n",
                         metal_source_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        // Compile the .metal shader live using macOS's built-in Metal runtime compiler
        // (no offline MetalToolchain Xcode component download required!).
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

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}
