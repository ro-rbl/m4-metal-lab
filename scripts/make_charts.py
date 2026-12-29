#!/usr/bin/env python3
"""Run all 3 Apple M4 Metal benchmarks, save results/benchmark.json, and render clean SVG charts (Python stdlib only)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def run_and_extract_json(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    print(proc.stdout, end="", flush=True)
    for line in proc.stdout.splitlines():
        if line.startswith("JSON: "):
            return json.loads(line[len("JSON: "):])
    raise RuntimeError(f"No JSON: line found in output of {' '.join(cmd)}")


def render_bandwidth_svg(bw: dict[str, Any], out_path: Path) -> None:
    points = bw["points"]
    ceil_gbps = float(bw["theoretical_gbps"])
    max_val = max(max(p["read_gbps"], p["copy_gbps"]) for p in points)
    y_max = max(ceil_gbps * 1.15, max_val * 1.12)

    w, h = 760, 380
    pad_l, pad_r, pad_t, pad_b = 70, 30, 56, 60
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def x_pos(i: int) -> float:
        return pad_l + (plot_w * i) / max(1, len(points) - 1)

    def y_pos(v: float) -> float:
        return pad_t + plot_h * (1.0 - v / y_max)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="{pad_l}" y="30" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="16" font-weight="700">Apple M4 Unified-Memory Bandwidth &amp; Cache Cliff (4 MB → 256 MB)</text>',
        f'<text x="{pad_l}" y="47" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Raw Metal float4 shaders — 4 MB hits on-chip cache (&gt;120 GB/s), 16–256 MB shows true DRAM bandwidth</text>',
    ]

    # Gridlines
    for tick in [0, 40, 80, 120, 160, 200]:
        if tick <= y_max:
            yp = y_pos(tick)
            lines.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="#21262d" stroke-width="1"/>')
            lines.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" fill="#8b949e" font-family="ui-monospace,Menlo,monospace" font-size="11">{tick}</text>')

    # 120 GB/s theoretical DRAM ceiling line
    y_ceil = y_pos(ceil_gbps)
    lines.append(f'<line x1="{pad_l}" y1="{y_ceil:.1f}" x2="{w - pad_r}" y2="{y_ceil:.1f}" stroke="#f85149" stroke-width="1.5" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{w - pad_r - 4}" y="{y_ceil - 6:.1f}" text-anchor="end" fill="#f85149" font-family="ui-monospace,Menlo,monospace" font-size="11">M4 DRAM ceiling: {ceil_gbps:.0f} GB/s</text>')

    # Series paths
    read_pts = " ".join(f"{x_pos(i):.1f},{y_pos(p['read_gbps']):.1f}" for i, p in enumerate(points))
    copy_pts = " ".join(f"{x_pos(i):.1f},{y_pos(p['copy_gbps']):.1f}" for i, p in enumerate(points))
    lines.append(f'<polyline fill="none" stroke="#58a6ff" stroke-width="2.6" points="{copy_pts}"/>')
    lines.append(f'<polyline fill="none" stroke="#3fb950" stroke-width="2.6" points="{read_pts}"/>')

    for i, p in enumerate(points):
        xp = x_pos(i)
        yr = y_pos(p["read_gbps"])
        yc = y_pos(p["copy_gbps"])
        lines.append(f'<circle cx="{xp:.1f}" cy="{yc:.1f}" r="4.5" fill="#58a6ff"/>')
        lines.append(f'<circle cx="{xp:.1f}" cy="{yr:.1f}" r="4.5" fill="#3fb950"/>')
        lines.append(f'<text x="{xp:.1f}" y="{yc - 9:.1f}" text-anchor="middle" fill="#79c0ff" font-family="ui-monospace,Menlo,monospace" font-size="10">{p["copy_gbps"]:.0f}</text>')
        lines.append(f'<text x="{xp:.1f}" y="{yr + 15:.1f}" text-anchor="middle" fill="#56d364" font-family="ui-monospace,Menlo,monospace" font-size="10">{p["read_gbps"]:.0f}</text>')
        lines.append(f'<text x="{xp:.1f}" y="{h - pad_b + 20}" text-anchor="middle" fill="#c9d1d9" font-family="ui-monospace,Menlo,monospace" font-size="11">{p["mb"]} MB</text>')

    # Legend & axis labels
    lines.append(f'<text x="18" y="{pad_t + plot_h / 2:.1f}" transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})" text-anchor="middle" fill="#8b949e" font-family="ui-monospace,Menlo,monospace" font-size="11">Bandwidth (GB/s)</text>')
    lines.append(f'<rect x="{pad_l}" y="{h - 24}" width="12" height="4" fill="#3fb950"/>')
    lines.append(f'<text x="{pad_l + 18}" y="{h - 19}" fill="#c9d1d9" font-family="ui-monospace,Menlo,monospace" font-size="11">Read-Only Stream (LLM weight read pattern)</text>')
    lines.append(f'<rect x="{pad_l + 325}" y="{h - 24}" width="12" height="4" fill="#58a6ff"/>')
    lines.append(f'<text x="{pad_l + 343}" y="{h - 19}" fill="#c9d1d9" font-family="ui-monospace,Menlo,monospace" font-size="11">Copy Read+Write Stream</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_matvec_svg(mv: dict[str, Any], out_path: Path) -> None:
    # Visualize the larger 8B MLP FFN (14336 x 4096) & 8B Attention (4096 x 4096) speedups
    ffn = mv["shapes"][1]
    attn = mv["shapes"][0]

    bars = [
        ("C++ CPU (-O3)", ffn["cpu_ms"], "#8b949e", "1.0x"),
        ("Metal fp16 naive", ffn["naive_ms"], "#d29922", f"{ffn['cpu_ms'] / ffn['naive_ms']:.1f}x"),
        ("Metal fp16 SIMD", ffn["fp16_ms"], "#58a6ff", f"{ffn['cpu_ms'] / ffn['fp16_ms']:.1f}x"),
        ("Metal Q4_0 SIMD (4-bit)", ffn["q4_ms"], "#3fb950", f"{ffn['q4_vs_cpu']:.1f}x ({ffn['q4_vs_fp16']:.2f}x vs fp16)"),
    ]

    w, h = 760, 320
    pad_l, pad_r, pad_t = 195, 165, 72
    bar_h, gap = 36, 18
    plot_w = w - pad_l - pad_r
    max_ms = max(b[1] for b in bars)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="24" y="30" fill="#f0f6fc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="16" font-weight="700">Apple M4 Metal: 8B-LLM MLP Layer (14336 × 4096) — Lower Is Faster</text>',
        f'<text x="24" y="48" fill="#8b949e" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">Packing 117.4 MB fp16 weights → 33.0 MB Q4_0 (3.56× smaller) yields {ffn["q4_vs_fp16"]:.2f}× real speedup ({ffn["q4_cosine"]:.4f} cosine sim)</text>',
    ]

    for idx, (label, ms, color, tag) in enumerate(bars):
        y = pad_t + idx * (bar_h + gap)
        bw = max(6.0, (ms / max_ms) * plot_w)
        lines.append(f'<text x="{pad_l - 12}" y="{y + 22}" text-anchor="end" fill="#c9d1d9" font-family="ui-monospace,Menlo,monospace" font-size="12">{label}</text>')
        lines.append(f'<rect x="{pad_l}" y="{y + 4}" width="{bw:.1f}" height="{bar_h - 8}" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{pad_l + bw + 10:.1f}" y="{y + 22}" fill="#f0f6fc" font-family="ui-monospace,Menlo,monospace" font-size="12" font-weight="600">{ms:.3f} ms  ·  {tag}</text>')

    lines.append(
        f'<text x="24" y="{h - 18}" fill="#8b949e" font-family="ui-monospace,Menlo,monospace" font-size="11">'
        f'Also measured 8B Attention (4096×4096): CPU {attn["cpu_ms"]:.2f}ms → fp16 SIMD {attn["fp16_ms"]:.3f}ms → Q4_0 SIMD {attn["q4_ms"]:.3f}ms ({attn["q4_vs_fp16"]:.2f}× vs fp16, {attn["q4_vs_cpu"]:.1f}× vs CPU)'
        f'</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    r_vadd = run_and_extract_json(["./build/01_vector_add", "kernels/01_vector_add.metal"])
    r_py = run_and_extract_json([sys.executable, "scripts/py_vector_add_bench.py"])
    print("")
    r_bw = run_and_extract_json(["./build/02_bandwidth", "kernels/02_bandwidth.metal"])
    print("")
    r_mv = run_and_extract_json(["./build/03_llm_matvec", "kernels/03_llm_matvec.metal"])

    combined = {
        "step1_vector_add": r_vadd,
        "step1_python": r_py,
        "step2_bandwidth": r_bw,
        "step3_llm_matvec": r_mv,
    }
    json_path = RESULTS_DIR / "benchmark.json"
    json_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")

    bw_svg = RESULTS_DIR / "chart_bandwidth_cliff.svg"
    mv_svg = RESULTS_DIR / "chart_llm_matvec.svg"
    render_bandwidth_svg(r_bw, bw_svg)
    render_matvec_svg(r_mv, mv_svg)

    print(f"\nSaved:\n  {json_path}\n  {bw_svg}\n  {mv_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
