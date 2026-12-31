# m4-metal-lab

Three small GPU programs for Macs with Apple silicon, written to be read and changed. Each one is a short Metal kernel plus a small C++ (Objective-C++) program that runs it, times it and checks the answer against the CPU.

1. **Vector add:** add two arrays of 10 million numbers, in two ways.
2. **Memory speed:** measure how fast the GPU can read and copy buffers from 4 MB to 256 MB.
3. **Matrix times vector:** the main operation inside a language model, with 16-bit weights and with packed 4-bit weights.

There are no libraries to install. The programs use only what comes with macOS and Apple's Command Line Tools.

## What you need

- A Mac with Apple silicon (M1 or later). It does not run on Intel Macs, Linux or Windows, and `make` tells you so.
- Apple's Command Line Tools, which include `git`, `make`, the compiler and `python3`. Full Xcode is not needed. If you do not have the tools, run:

  ```bash
  xcode-select --install
  ```

- About 1.2 GB of free memory.

It has been tested only on an M4 MacBook Air with macOS 27.3.1. The code compiles for macOS 11 and later, and the kernels need no newer Metal version than macOS 11 has, so other Apple silicon Macs should work too, but that has not been tried.

## Install

```bash
git clone https://github.com/ro-rbl/m4-metal-lab.git
cd m4-metal-lab
make build
```

This puts three programs in the `build` folder. Nothing is installed anywhere else, so to remove the project, delete its folder.

## Use

Run everything from the project folder. Start by checking that it works on your Mac:

```bash
make test
```

The end of the output looks like this:

```text
Step 3, 14336 x 4096 matrix times vector
PASS  fp16 matches the CPU (max difference 1.0e-03, limit 5e-02)
PASS  4-bit matches the CPU (max difference 2.5e-06, limit 1e-03)
PASS  4-bit stays close to fp32 (cosine similarity 0.9977, limit 0.99)
fast  4-bit is 3.53x as fast as fp16 (expected: over 2)
fast  4-bit is 95.3x as fast as one CPU thread (expected: over 20)

Correctness: 9 of 9 checks passed.
Speed: 6 of 7 checks met thresholds picked on one Apple M4 (for information only).
```

The correctness checks must all pass. The speed checks only inform you. A line that starts with `SLOW` is normal on another chip or a busy Mac, and it also happens on the M4 where the thresholds were picked. To treat slow results as failures, run `python3 tests/verify_all.py --strict-speed`. The comparison with one CPU thread is a rough check, not a fair race between the CPU and the GPU.

To see the measurements themselves:

```bash
make run                  # all three programs and a plain-Python version of the first
./build/03_llm_matvec     # just one of them
```

To experiment, edit a file in `kernels/` and run its program again. macOS compiles the kernels each time a program starts, so you only need `make build` after changing a file in `src/`.

To measure your own Mac and redraw the charts:

```bash
make charts
```

This overwrites the saved measurements and charts in `results/`. To get the originals back, run `git checkout results`.

## Where to start reading

1. [kernels/01_vector_add.metal](kernels/01_vector_add.metal) is the shortest kernel file. It adds one `float` per thread, then one `float4` (four floats) per thread.
2. [src/metal_utils.h](src/metal_utils.h) loads a kernel and allocates memory that the CPU and GPU share, so nothing has to be copied between them.
3. [kernels/02_bandwidth.metal](kernels/02_bandwidth.metal) introduces `simd_sum`, which adds up a value across a group of 32 threads.
4. [kernels/03_llm_matvec.metal](kernels/03_llm_matvec.metal) has three versions of the same matrix-vector multiply, each building on the one before.

## Saved results

These numbers come from [results/benchmark.json](results/benchmark.json), measured in one session on an M4 MacBook Air with a 10-core GPU and 24 GB of memory. GPU times are medians of 11 or 15 runs and count only the time the GPU was working, not the time to send it the work.

The Mac was probably busy with something else during that session, so treat the numbers as one example and not as the best an M4 can do. The single-thread CPU times in the file are especially slow: 14.2 ms for step 1, and 44.5 ms and 188.5 ms for the two matrices in step 3. In later runs on the same Mac, the same CPU loops took 1.3 to 3.2 ms, 7.9 to 12.4 ms and 28 to 50 ms. For that reason this page does not claim a speedup over the CPU.

### Step 1: vector add

| Version | Time | Memory traffic |
|---|---|---|
| Metal, one `float` per thread | 1.83 ms | 65.5 GB/s |
| Metal, one `float4` per thread | 1.71 ms | 70.2 GB/s |

Both give exactly the same values as the CPU. The `float4` version was 7% faster in this session, but in later runs either one could win. In most later runs, one CPU thread was about as fast as the GPU at this task.

### Step 2: memory speed

![Line chart of GPU read and copy speed on an Apple M4 for buffers from 4 MB to 256 MB. All points lie between 41 and 75 GB/s, below the 120 GB/s that Apple lists for the chip.](results/chart_bandwidth.svg)

Apple lists 120 GB/s of memory bandwidth for the M4. In this session, buffers of 32 MB and more reached 53 to 75 GB/s.

You might expect small buffers to be faster, because they can fit in on-chip caches. This session does not show that. In some later runs on the same Mac, copies of 4 MB and 8 MB went above 120 GB/s, which is more than the listed speed of main memory, but in others they did not. Run it a few times on your own Mac and compare.

On chips other than the plain M4, the program and the chart show only the measured speed, because the limit is different for each chip.

### Step 3: matrix times vector

![Bar chart of GPU time to multiply a 14336 by 4096 matrix by a vector on an Apple M4: 2.232 ms for naive fp16, 1.870 ms for fp16 with SIMD groups, 0.479 ms for 4-bit with SIMD groups.](results/chart_llm_matvec.svg)

| Matrix | Weights, fp16 → 4-bit | fp16, naive | fp16, SIMD groups | 4-bit, SIMD groups | 4-bit vs fp16, SIMD groups |
|---|---|---|---|---|---|
| 4096 × 4096 | 33.6 MB → 9.4 MB | 0.825 ms | 0.467 ms | 0.140 ms | 3.33× as fast |
| 14336 × 4096 | 117.4 MB → 33.0 MB | 2.232 ms | 1.870 ms | 0.479 ms | 3.90× as fast |

The 4-bit weights take 3.56 times less space. Both SIMD-group versions read memory at a similar speed (63 to 72 GB/s), so the one with less to read finishes sooner. In later runs on the same Mac, which was often busy, the 4-bit version was between 1.4 and 4.4 times as fast as fp16.

The GPU's 4-bit result matches the same 4-bit calculation on the CPU to within 0.000003. Rounding the weights to 4 bits does change the answer a little: its cosine similarity to the full-precision result is 0.9977, where 1 means the same direction.

## Limits

- The weights are made-up random numbers in the shapes of a typical 8B language model. No real model is loaded and no text is generated.
- The 4-bit format is modeled on `Q4_0` from llama.cpp and has the same size, 18 bytes for every 32 weights. The order of the weights and the way the scale is chosen are different, so it cannot read GGUF files.
- The CPU versions use one thread and plain loops. They are there to check the GPU's answers, not to show how fast the CPU can be.
- Times change with the chip, its temperature and whatever else the Mac is doing. The programs measure single operations, not whole applications.

## License

MIT. See [LICENSE](LICENSE).
