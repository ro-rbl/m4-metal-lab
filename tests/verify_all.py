#!/usr/bin/env python3
"""Run the three programs and check their results.

Correctness checks must always pass. Speed checks use thresholds picked on one Apple M4.
They only inform, because another chip or a busy Mac can miss them with nothing being
wrong. Pass --strict-speed to make them count as failures too.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_json(cmd: list[str]) -> dict:
    if not (ROOT / cmd[0]).exists():
        raise SystemExit(f"{cmd[0]} is missing. Run 'make build' first, or use 'make test'.")
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"{proc.stdout}{proc.stderr}FAIL  {cmd[0]} stopped with exit code {proc.returncode}")
    for line in proc.stdout.splitlines():
        if line.startswith("JSON: "):
            return json.loads(line[len("JSON: "):])
    raise SystemExit(f"FAIL  {cmd[0]} printed no JSON line")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the results of the three Metal programs.")
    parser.add_argument("--strict-speed", action="store_true", help="also fail when a speed check is missed")
    strict = parser.parse_args().strict_speed

    correct: list[bool] = []
    fast: list[bool] = []

    def check(ok: bool, text: str) -> None:
        correct.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {text}", flush=True)

    def speed(ok: bool, text: str) -> None:
        fast.append(ok)
        print(f"{'fast' if ok else 'SLOW'}  {text}", flush=True)

    # Step 1: both GPU kernels must match the CPU exactly.
    r1 = run_json(["./build/01_vector_add", "kernels/01_vector_add.metal"])
    print(f"Step 1, vector add, on {r1['device']}")
    check(r1["max_abs_err_f32"] == 0, "float kernel matches the CPU exactly")
    check(r1["max_abs_err_f4"] == 0, "float4 kernel matches the CPU exactly")
    speed(r1["gpu_f4_gbps"] > r1["gpu_f32_gbps"],
          f"float4 {r1['gpu_f4_gbps']:.1f} GB/s, float {r1['gpu_f32_gbps']:.1f} GB/s (expected: float4 ahead)")

    # Step 2: the program itself compares every sum and every copied byte, and exits with an error on a mismatch.
    r2 = run_json(["./build/02_bandwidth", "kernels/02_bandwidth.metal"])
    pts = {p["mb"]: p for p in r2["points"]}
    print("Step 2, memory speed")
    check(sorted(pts) == [4, 8, 16, 32, 64, 128, 256], "sums and copies are exact at all 7 buffer sizes")
    speed(pts[4]["copy_gbps"] > pts[128]["copy_gbps"],
          f"copy {pts[4]['copy_gbps']:.1f} GB/s at 4 MB, {pts[128]['copy_gbps']:.1f} GB/s at 128 MB (expected: 4 MB ahead)")
    speed(pts[128]["read_gbps"] > 50.0, f"read {pts[128]['read_gbps']:.1f} GB/s at 128 MB (expected: over 50)")

    # Step 3: the GPU must agree with the CPU within rounding, and 4-bit must stay close to fp32.
    r3 = run_json(["./build/03_llm_matvec", "kernels/03_llm_matvec.metal"])
    for shape in r3["shapes"]:
        print(f"Step 3, {shape['rows']} x {shape['cols']} matrix times vector")
        check(shape["err_fp16"] < 0.05, f"fp16 matches the CPU (max difference {shape['err_fp16']:.1e}, limit 5e-02)")
        check(shape["err_q4_exact"] < 1e-3, f"4-bit matches the CPU (max difference {shape['err_q4_exact']:.1e}, limit 1e-03)")
        check(shape["q4_cosine"] > 0.99, f"4-bit stays close to fp32 (cosine similarity {shape['q4_cosine']:.4f}, limit 0.99)")
        speed(shape["q4_vs_fp16"] > 2.0, f"4-bit is {shape['q4_vs_fp16']:.2f}x as fast as fp16 (expected: over 2)")
        speed(shape["q4_vs_cpu"] > 20.0, f"4-bit is {shape['q4_vs_cpu']:.1f}x as fast as one CPU thread (expected: over 20)")

    print(f"\nCorrectness: {sum(correct)} of {len(correct)} checks passed.")
    print(f"Speed: {sum(fast)} of {len(fast)} checks met thresholds picked on one Apple M4"
          f"{'.' if strict else ' (for information only).'}")
    return 0 if all(correct) and (all(fast) or not strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
