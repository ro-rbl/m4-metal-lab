#!/usr/bin/env python3
"""End-to-end verification suite for m4-metal-lab: checks numerical accuracy and physical M4 GPU scaling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Command failed: {cmd}\n{proc.stdout}\n{proc.stderr}"
    for line in proc.stdout.splitlines():
        if line.startswith("JSON: "):
            return json.loads(line[len("JSON: "):])
    raise AssertionError(f"Missing JSON output from {cmd}")


def main() -> int:
    # 1. Step 1: Vector Add exact match (0.0 error)
    r1 = run_json(["./build/01_vector_add", "kernels/01_vector_add.metal"])
    assert r1["max_abs_err_f32"] == 0, f"f32 mismatch: {r1}"
    assert r1["max_abs_err_f4"] == 0, f"f4 mismatch: {r1}"
    assert r1["gpu_f4_gbps"] > r1["gpu_f32_gbps"], "Expected float4 vectorized loads to beat scalar float"
    print(f"[PASS] Step 1 vector_add: err=0, float4={r1['gpu_f4_gbps']:.1f} GB/s > naive={r1['gpu_f32_gbps']:.1f} GB/s")

    # 2. Step 2: Memory bandwidth sanity & cache cliff
    r2 = run_json(["./build/02_bandwidth", "kernels/02_bandwidth.metal"])
    pts = {p["mb"]: p for p in r2["points"]}
    assert pts[4]["copy_gbps"] > pts[128]["copy_gbps"], "Expected 4 MB cache burst > 128 MB DRAM bandwidth"
    assert pts[128]["read_gbps"] > 50.0, f"Unexpectedly low DRAM read bandwidth: {pts[128]}"
    print(f"[PASS] Step 2 bandwidth: 4MB cache={pts[4]['copy_gbps']:.1f} GB/s -> 128MB DRAM={pts[128]['read_gbps']:.1f} GB/s")

    # 3. Step 3: Real 8B LLM MatVec accuracy & Q4_0 speedup over fp16
    r3 = run_json(["./build/03_llm_matvec", "kernels/03_llm_matvec.metal"])
    for shape in r3["shapes"]:
        assert shape["err_fp16"] < 0.05, f"fp16 error too large: {shape}"
        assert shape["err_q4_exact"] < 1e-3, f"Q4_0 GPU vs CPU dequant mismatch: {shape}"
        assert shape["q4_cosine"] > 0.99, f"Q4_0 cosine similarity too low: {shape}"
        assert shape["q4_vs_fp16"] > 2.0, f"Expected Q4_0 > 2x faster than fp16: {shape}"
        assert shape["q4_vs_cpu"] > 20.0, f"Expected Q4_0 > 20x faster than CPU: {shape}"
        print(
            f"[PASS] Step 3 {shape['label']} ({shape['rows']}x{shape['cols']}): "
            f"exact_err={shape['err_q4_exact']:.2e}, cos={shape['q4_cosine']:.5f}, "
            f"Q4_0={shape['q4_vs_fp16']:.2f}x vs fp16 / {shape['q4_vs_cpu']:.1f}x vs CPU"
        )

    print("\nALL 3 METAL KERNEL VERIFICATION SUITES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
