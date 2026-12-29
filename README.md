# m4-metal-lab

**Raw Apple Silicon M4 GPU kernels written from scratch in Metal — from a 15-line vector add to a real `llama.cpp`-style packed 4-bit (`Q4_0`) LLM matrix-vector engine.**

Zero PyTorch, zero Ollama, zero external dependencies, and **zero Xcode MetalToolchain download needed** — every `.metal` shader compiles live at runtime via macOS's built-in Metal compiler (`newLibraryWithSource`) and runs directly on your M4's 10 GPU cores over 24 GB unified memory.

---

## Real Results (Apple M4 MacBook Air, 10-Core GPU, 24 GB Unified Memory)

### Step 1 — "Hello Silicon": 10,000,000 Float32 Vector Add (`120 MB` Traffic)
- **Lesson:** Launching 1 GPU thread per scalar `float` (4 bytes) can actually *lose* to a single compiled M4 CPU core because of thread-scheduling overhead and narrow memory reads. Switching to **128-bit vectorized `float4` loads** (4 floats per thread, 4× fewer threads) immediately unlocks GPU memory bandwidth with **0.0 exact numerical error**.

### Step 2 — Measuring M4's Real Speed Limit: Unified-Memory Bandwidth & Cache Cliff
- **Lesson:** Generating tokens on a Mac is almost never limited by math speed — it is limited by **memory bandwidth** (how many GB/s the GPU can stream weights out of RAM, with Apple M4's theoretical DRAM ceiling at **120 GB/s**).
- Sweeping working-set sizes from **4 MB → 256 MB** exposes the physical **on-chip cache-to-DRAM cliff**: small buffers (4–8 MB) burst **above 120 GB/s** inside Apple's System Level Cache, while large LLM-sized buffers (32–256 MB) settle at true unified DRAM speed (**~80–93 GB/s**).

![Apple M4 Unified-Memory Bandwidth & Cache Cliff](results/chart_bandwidth_cliff.svg)

### Step 3 — The Core LLM Operation: `fp16` vs. Packed 4-Bit (`Q4_0`) Matrix-Vector Multiply
Every single token an 8B LLM generates runs dozens of matrix-vector multiplications `y = W * x`:
- **Attention projection (`4096 × 4096`):** `33.6 MB` in `fp16` → **`9.4 MB`** in `Q4_0` (**3.56× smaller**)
- **MLP FFN projection (`14336 × 4096`):** `117.4 MB` in `fp16` → **`33.0 MB`** in `Q4_0` (**3.56× smaller**)

Our `q4_matvec_simd` shader packs every 32 weights into an authentic 18-byte `BlockQ4_0` struct (`1 fp16 scale + 16 bytes` holding two 4-bit integers per byte), unpacks them **on the fly inside GPU registers**, and sums across 32 threads in a single hardware instruction (`simd_sum`). Because it moves **3.56× fewer bytes** across unified RAM, it runs **~3.3× to 3.9× faster than `fp16` SIMD** and **75×+ faster than compiled C++ CPU** while matching the exact C++ `Q4_0` reference to **`~2e-6`** (`cosine_sim = 0.9977` vs. original `fp32`)!

![Apple M4 Metal 8B-LLM MLP Layer Speedup](results/chart_llm_matvec.svg)

---

## Guided Tour of the Code (Start Reading Here!)

1. **[kernels/01_vector_add.metal](kernels/01_vector_add.metal)** — Start here: 30 lines comparing scalar `float` vs. vectorized `float4` GPU threads.
2. **[src/metal_utils.h](src/metal_utils.h)** — Shows how Apple Silicon **Unified Memory** (`MTLResourceStorageModeShared`) lets the CPU and GPU read the exact same RAM buffer with zero copying.
3. **[kernels/02_bandwidth.metal](kernels/02_bandwidth.metal)** — Introduces `simd_sum` (summing across 32 threads in hardware without slow RAM writes) to measure true M4 read bandwidth.
4. **[kernels/03_llm_matvec.metal](kernels/03_llm_matvec.metal)** — Three progressive LLM kernels side by side:
   - `fp16_matvec_naive` (1 thread per row — simple but slow)
   - `fp16_matvec_simd` (32-thread SIMD group cooperating on each row with `half4` loads)
   - `q4_matvec_simd` (packed 18-byte `Q4_0` blocks unpacked on the fly in registers — physically proves why quantized LLMs fly on Apple Silicon!)

## Quickstart

```bash
# Build all 3 binaries (< 1 second, zero external dependencies)
make build

# Run all 3 benchmarks + Python baseline live on your M4 GPU
make run

# Regenerate results/benchmark.json and both SVG charts
make charts

# Run automated numerical & speedup verification suite
make test
```

*(Tip: edit any `.metal` file in `kernels/` and rerun `./build/03_llm_matvec` immediately — shaders compile live at runtime!)*

## License

MIT — see [LICENSE](LICENSE).
