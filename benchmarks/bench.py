#!/usr/bin/env python3
"""
Unified Benchmark & Parity Suite: GlintOCR (Rust) vs RapidOCR / OnnxOCR (Python).

Examples:
    python benchmarks/bench.py --mode glint-py --preset ppocrv6-small
    python benchmarks/bench.py --mode all --preset ppocrv6-small --runs 10
    python benchmarks/bench.py --mode onnxocr --onnxocr-dir /path/to/OnnxOCR
"""

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_peak_rss_mb() -> float:
    if sys.platform == "win32":
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 * 1024)
        return 0.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 * 1024) if sys.platform == "darwin" else usage / 1024.0


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = curr
    return prev[-1]


def char_similarity(ref: str, hyp: str) -> float:
    ref_n, hyp_n = "".join(ref.split()), "".join(hyp.split())
    if not ref_n and not hyp_n:
        return 1.0
    return max(0.0, 1.0 - levenshtein(ref_n, hyp_n) / max(len(ref_n), len(hyp_n), 1))


def bench_glint_py(
    images: List[Path], preset: str, threads: int, arena: bool, warmup: int, runs: int
) -> Optional[Dict]:
    try:
        import glintocr
    except ImportError:
        return None

    t0 = time.perf_counter()
    engine = glintocr.GlintOCR(
        preset=preset, use_cls=False, threads=threads, enable_cpu_mem_arena=arena
    )
    init_ms = (time.perf_counter() - t0) * 1000.0

    per_image = {}
    for img in images:
        for _ in range(warmup):
            engine(img)
        times, last = [], None
        for _ in range(runs):
            ts = time.perf_counter()
            last = engine(img)
            times.append((time.perf_counter() - ts) * 1000.0)
        times.sort()
        per_image[img.name] = {
            "mean_ms": statistics.mean(times),
            "p50_ms": times[len(times) // 2],
            "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))],
            "lines": len(last),
            "text": last.text,
            "timings": last.timings.to_dict(),
        }

    return {
        "engine": f"GlintOCR-PyO3 ({preset}, {'arena' if arena else 'low-mem'})",
        "init_ms": init_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "images": per_image,
    }


def bench_rapidocr(
    images: List[Path], preset: str, threads: int, warmup: int, runs: int
) -> Optional[Dict]:
    try:
        from rapidocr import ModelType, OCRVersion, RapidOCR
    except ImportError:
        return None

    preset_map = {
        "ppocrv6-tiny": (OCRVersion.PPOCRV6, ModelType.TINY),
        "ppocrv6-small": (OCRVersion.PPOCRV6, ModelType.SMALL),
        "ppocrv6-medium": (OCRVersion.PPOCRV6, ModelType.MEDIUM),
        "ppocrv5-mobile": (OCRVersion.PPOCRV5, ModelType.MOBILE),
        "ppocrv5-server": (OCRVersion.PPOCRV5, ModelType.SERVER),
    }
    if preset not in preset_map:
        return None

    ocr_ver, model_type = preset_map[preset]
    t0 = time.perf_counter()
    engine = RapidOCR(
        params={
            "Global.use_cls": False,
            "Det.ocr_version": ocr_ver,
            "Rec.ocr_version": ocr_ver,
            "Det.model_type": model_type,
            "Rec.model_type": model_type,
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        }
    )
    init_ms = (time.perf_counter() - t0) * 1000.0

    per_image = {}
    for img in images:
        for _ in range(warmup):
            engine(str(img))
        times, last = [], None
        for _ in range(runs):
            ts = time.perf_counter()
            last = engine(str(img))
            times.append((time.perf_counter() - ts) * 1000.0)
        times.sort()
        txts = list(last.txts) if last and last.txts else []
        per_image[img.name] = {
            "mean_ms": statistics.mean(times),
            "p50_ms": times[len(times) // 2],
            "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))],
            "lines": len(txts),
            "text": "\n".join(txts),
        }

    return {
        "engine": f"RapidOCR-Python ({preset})",
        "init_ms": init_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "images": per_image,
    }


def bench_onnxocr(
    images: List[Path], onnxocr_dir: Optional[Path], warmup: int, runs: int
) -> Optional[Dict]:
    if onnxocr_dir is not None:
        sys.path.insert(0, str(onnxocr_dir))
    try:
        import cv2
        import numpy as np
        from PIL import Image
        from onnxocr.onnx_paddleocr import ONNXPaddleOcr
    except ImportError:
        return None

    t0 = time.perf_counter()
    model = ONNXPaddleOcr(use_angle_cls=False, use_gpu=False)
    init_ms = (time.perf_counter() - t0) * 1000.0

    per_image = {}
    for img in images:
        bgr = cv2.imread(str(img))
        if bgr is None:
            bgr = np.array(Image.open(img).convert("RGB"))[:, :, ::-1].copy()
        for _ in range(warmup):
            model.ocr(bgr)
        times, last = [], None
        for _ in range(runs):
            ts = time.perf_counter()
            last = model.ocr(bgr)
            times.append((time.perf_counter() - ts) * 1000.0)
        times.sort()
        txts = [item[1][0] for item in last[0]] if last and last[0] else []
        per_image[img.name] = {
            "mean_ms": statistics.mean(times),
            "p50_ms": times[len(times) // 2],
            "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))],
            "lines": len(txts),
            "text": "\n".join(txts),
        }

    return {
        "engine": "OnnxOCR (PP-OCRv5, Python)",
        "init_ms": init_ms,
        "peak_rss_mb": get_peak_rss_mb(),
        "images": per_image,
    }


def bench_glint_cli(
    cli_bin: Path, images: List[Path], preset: str, threads: int, arena: bool, warmup: int, runs: int
) -> Optional[Dict]:
    if not cli_bin.exists():
        return None

    per_image = {}
    extra = ["--arena"] if arena else []
    for img in images:
        out = subprocess.check_output(
            [
                str(cli_bin),
                "bench",
                str(img),
                "--preset",
                preset,
                "--threads",
                str(threads),
                "--warmup",
                str(warmup),
                "--runs",
                str(runs),
                *extra,
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        mean_ms = p50_ms = p95_ms = 0.0
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Mean :"):
                mean_ms = float(s.split()[2])
            elif s.startswith("P50  :"):
                p50_ms = float(s.split()[2])
            elif s.startswith("P95  :"):
                p95_ms = float(s.split()[2])

        parsed = json.loads(
            subprocess.check_output(
                [
                    str(cli_bin),
                    "ocr",
                    str(img),
                    "--preset",
                    preset,
                    "--threads",
                    str(threads),
                    "--format",
                    "json",
                    *extra,
                ],
                text=True,
                encoding="utf-8",
            )
        )
        per_image[img.name] = {
            "mean_ms": mean_ms,
            "p50_ms": p50_ms,
            "p95_ms": p95_ms,
            "lines": len(parsed["lines"]),
            "text": "\n".join(l["text"] for l in parsed["lines"]),
            "timings": parsed["timings"],
        }

    return {"engine": f"GlintOCR-CLI ({preset})", "images": per_image}


def main():
    parser = argparse.ArgumentParser(description="Benchmark GlintOCR vs RapidOCR / OnnxOCR")
    parser.add_argument("--images-dir", type=Path, default=Path(__file__).parent / "samples")
    parser.add_argument("--preset", default="ppocrv6-small")
    parser.add_argument("--threads", type=int, default=min(os.cpu_count() or 4, 8))
    parser.add_argument("--arena", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--onnxocr-dir", type=Path, default=None)
    parser.add_argument(
        "--cli-bin",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "target"
        / "release"
        / ("glintocr.exe" if sys.platform == "win32" else "glintocr"),
    )
    parser.add_argument(
        "--mode",
        choices=["all", "glint-cli", "glint-py", "rapidocr", "onnxocr"],
        default="glint-py",
    )
    args = parser.parse_args()

    images = sorted(
        p for p in args.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not images:
        print(f"No images found in {args.images_dir}", file=sys.stderr)
        sys.exit(1)

    results = []
    if args.mode in ("all", "glint-cli"):
        r = bench_glint_cli(args.cli_bin, images, args.preset, args.threads, args.arena, args.warmup, args.runs)
        if r:
            results.append(r)
    if args.mode in ("all", "glint-py"):
        r = bench_glint_py(images, args.preset, args.threads, args.arena, args.warmup, args.runs)
        if r:
            results.append(r)
    if args.mode in ("all", "rapidocr"):
        r = bench_rapidocr(images, args.preset, args.threads, args.warmup, args.runs)
        if r:
            results.append(r)
    if args.mode in ("all", "onnxocr"):
        r = bench_onnxocr(images, args.onnxocr_dir, args.warmup, args.runs)
        if r:
            results.append(r)

    print(json.dumps(results, ensure_ascii=False, indent=2))

    if len(results) >= 2:
        base = results[0]
        for other in results[1:]:
            print(f"\n=== {base['engine']} vs {other['engine']} ===", file=sys.stderr)
            for img in images:
                b, o = base["images"][img.name], other["images"][img.name]
                speedup = o["mean_ms"] / max(b["mean_ms"], 1e-6)
                sim = char_similarity(o["text"], b["text"]) * 100.0
                print(
                    f"  {img.name:20s} | {b['mean_ms']:6.1f} ms vs {o['mean_ms']:6.1f} ms "
                    f"| {speedup:5.2f}x | Sim: {sim:6.2f}%",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
