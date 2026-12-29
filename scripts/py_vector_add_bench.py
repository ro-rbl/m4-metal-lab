#!/usr/bin/env python3
"""Pure-Python baseline for Step 1 (10,000,000 float vector add) so we can compare Python vs C++ CPU vs M4 Metal GPU."""

from __future__ import annotations

import json
import time


def main() -> int:
    n = 10_000_000
    # Build two 10M float lists using the exact same formula as 01_vector_add.mm
    a = [((i * 17) % 1000) * 0.01 for i in range(n)]
    b = [((i * 31) % 1000) * 0.01 for i in range(n)]

    t0 = time.perf_counter()
    out = [x + y for x, y in zip(a, b)]
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Keep result observable so nothing is optimized away
    checksum = out[0] + out[n // 2] + out[-1]
    gbps = (3.0 * n * 4.0 / 1e9) / (wall_ms / 1000.0)
    print(f"Pure Python  : {wall_ms:.1f} ms  ({gbps:.2f} GB/s equiv)  [checksum={checksum:.2f}]")
    print("JSON:", json.dumps({"step": "01_python", "n": n, "python_ms": round(wall_ms, 2), "python_gbps": round(gbps, 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
