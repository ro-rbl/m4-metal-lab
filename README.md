![Bar chart of GPU time to multiply a 14336 by 4096 matrix by a vector on an Apple M4](results/chart_llm_matvec.svg)

# m4-metal-lab

**Three small, readable Metal GPU programs for Apple silicon Macs.**

Each program pairs one short Metal shader with an Objective-C++ runner that times it and verifies the answer against the CPU—zero external libraries, using only macOS and Apple's Command Line Tools.

## What's Inside

1. **Vector add** ([`kernels/01_vector_add.metal`](kernels/01_vector_add.metal)) — Adds two arrays of 10 million floats, comparing one `float` vs. one `float4` per thread.
2. **Memory speed** ([`kernels/02_bandwidth.metal`](kernels/02_bandwidth.metal)) — Measures GPU read/copy bandwidth across 4 MB–256 MB buffers using `simd_sum`.
3. **Matrix × vector** ([`kernels/03_llm_matvec.metal`](kernels/03_llm_matvec.metal)) — Benchmarks the core LLM decode operation in `fp16` vs. packed 4-bit weights (modeled on llama.cpp `Q4_0`, 18 bytes per 32 weights).

## Quick Start

Requires an Apple silicon Mac (M1 or later), ~1.2 GB free RAM, and Apple Command Line Tools (`xcode-select --install`; full Xcode is not needed).

```bash
git clone https://github.com/ro-rbl/m4-metal-lab.git
cd m4-metal-lab
make build
make test
```

Sample `make test` output:

```text
Step 3, 14336 x 4096 matrix times vector
PASS  fp16 matches the CPU (max difference 1.0e-03, limit 5e-02)
PASS  4-bit matches the CPU (max difference 2.5e-06, limit 1e-03)
PASS  4-bit stays close to fp32 (cosine similarity 0.9977, limit 0.99)
fast  4-bit is 3.53x as fast as fp16 (expected: over 2)

Correctness: 9 of 9 checks passed.
```

## Usage

```bash
make run                  # run all three benchmarks (plus a Python baseline for step 1)
./build/03_llm_matvec     # run a single benchmark
make charts               # re-measure your Mac and redraw results/*.svg
```

macOS compiles `.metal` shaders at runtime, so editing `kernels/` needs no rebuild—only changes in `src/` need `make build`. To fail on slow speed thresholds too, run `python3 tests/verify_all.py --strict-speed`.

## Saved Results (M4 MacBook Air, 10-Core GPU, 24 GB)

From [`results/benchmark.json`](results/benchmark.json) (medians of 11–15 GPU runs; GPU compute time only).

| Matrix | Weight size (`fp16 → 4-bit`) | `fp16` naive | `fp16` SIMD | `4-bit` SIMD | 4-bit speedup |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `4096 × 4096` | `33.6 MB → 9.4 MB` | 0.825 ms | 0.467 ms | **0.140 ms** | **3.33×** |
| `14336 × 4096` | `117.4 MB → 33.0 MB` | 2.232 ms | 1.870 ms | **0.479 ms** | **3.90×** |

Both SIMD kernels read memory at ~63–72 GB/s, so packing weights 3.56× smaller finishes ~3.3×–3.9× sooner (1.4×–4.4× across later runs depending on system load). The 4-bit GPU output matches CPU 4-bit within `3e-6` and stays at `0.9977` cosine similarity against `fp32`.

![Line chart of GPU read and copy speed on an Apple M4 for buffers from 4 MB to 256 MB](results/chart_bandwidth.svg)

<details>
<summary><strong>Reading order, step 1 numbers & limits</strong></summary>

**Suggested reading order:**
1. [`kernels/01_vector_add.metal`](kernels/01_vector_add.metal) — `float` vs `float4` per thread (`1.83 ms` / `65.5 GB/s` vs `1.71 ms` / `70.2 GB/s`).
2. [`src/metal_utils.h`](src/metal_utils.h) — Kernel loading and unified CPU/GPU shared buffers.
3. [`kernels/02_bandwidth.metal`](kernels/02_bandwidth.metal) — `simd_sum` across 32-thread SIMD groups (reached 53–75 GB/s for ≥ 32 MB buffers in this session; small 4–8 MB buffers sometimes exceeded 120 GB/s in later runs).
4. [`kernels/03_llm_matvec.metal`](kernels/03_llm_matvec.metal) — Three progressive matrix-vector multiply kernels.

**Limits:**
- Uses synthetic random weights in 8B-LLM shapes (no real model loaded, cannot read GGUF files).
- Single-threaded CPU loops are only for correctness checks, not CPU speed benchmarks.
- Tested on an M4 MacBook Air (macOS 27.3.1); compiles for macOS 11+ on Apple silicon. Delete the folder to uninstall.

</details>

## License

[MIT](LICENSE)
