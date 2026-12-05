"""Deterministic benchmark harness for BondForge single-bond and batch throughput."""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
import tracemalloc
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bondforge import TermSheet  # noqa: E402
from bondforge.fast import (  # noqa: E402
    clear_fast_caches,
    prepare_batch,
    price_batch_from_yield,
)
from bondforge.reference import price_from_yield  # noqa: E402

_SEED = 20261204


def _collect_environment() -> dict[str, object]:
    """Collect CPU, OS, Python, and NumPy environment metadata."""
    cpu_name = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpu_name == "unknown" and cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                cpu_name = line.split(":", 1)[1].strip()
                break
    execution_target = "container" if Path("/.dockerenv").exists() else "host"
    return {
        "cpu": cpu_name,
        "cpu_count": os.cpu_count() or 1,
        "execution_target": execution_target,
        "harness_threads": 1,
        "machine": platform.machine(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "seed": _SEED,
    }


def _collect_data_assumptions(n_single: int) -> dict[str, object]:
    """Document deterministic generator ranges and benchmark phase definitions."""
    return {
        "batch_template_pool_size": 100,
        "batch_yield_range": [0.02, 0.0999],
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "chunk_size": 50000,
        "cold_e2e_definition": (
            "clear_fast_caches() + price_batch_from_yield(sheets, settles, ytms) "
            "including schedule generation"
        ),
        "coupon_rate_range": [0.04, 0.09],
        "day_counts": ["ACT/ACT ICMA", "30/360 US", "ACT/365F", "ACT/360", "30E/360"],
        "face_value": "1000",
        "frequencies": [1, 2, 4, 12],
        "issue_date_window": ["2024-01-15", "2024-04-13"],
        "maturity_years_range": [2, 9],
        "ref_definition": "Sequential Decimal price_from_yield over the identical 1,000-bond batch",
        "reprice_definition": "PreparedBatch.price(ytms_chunk) across pre-encoded 50k NumPy chunks",
        "settlement_offset_days_range": [90, 269],
        "single_bond_samples": n_single,
        "single_bond_template_pool_size": 64,
        "single_bond_yield_range": [0.01, 0.12],
        "warm_e2e_definition": (
            "price_batch_from_yield(sheets, settles, ytms) with warm LRU caches "
            "(includes PreparedBatch matrix packing)"
        ),
    }


def _build_templates(count: int, seed: int) -> tuple[list[TermSheet], list[date]]:
    """Build deterministic TermSheet templates across conventions."""
    rng = random.Random(seed)
    day_counts = ("ACT/ACT ICMA", "30/360 US", "ACT/365F", "ACT/360", "30E/360")
    freqs = (1, 2, 4, 12)
    sheets: list[TermSheet] = []
    settles: list[date] = []
    for i in range(count):
        issue = date(2024, 1, 15) + timedelta(days=i % 90)
        years = 2 + (i % 8)
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        ts = TermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.04") + Decimal(rng.randint(0, 50)) * Decimal("0.001"),
            frequency=freqs[i % len(freqs)],  # type: ignore[arg-type]
            day_count=day_counts[i % len(day_counts)],
            issue_date=issue,
            maturity_date=maturity,
            business_day_convention="unadjusted",
            calendar="weekend",
        )
        sheets.append(ts)
        settles.append(issue + timedelta(days=90 + (i % 180)))
    return sheets, settles


def _bench_single_latency(n_samples: int) -> dict[str, dict[str, float]]:
    """Measure p50/p95/p99 single-bond pricing latency in microseconds."""
    rng = random.Random(_SEED)
    sheets, settles = _build_templates(64, _SEED)
    ytms = [round(rng.uniform(0.01, 0.12), 6) for _ in range(n_samples)]
    clear_fast_caches()

    ref_us: list[float] = []
    fast_cold_us: list[float] = []
    prepared_list = [prepare_batch([ts], [dt]) for ts, dt in zip(sheets, settles, strict=True)]
    fast_warm_us: list[float] = []

    for i in range(n_samples):
        idx = i % len(sheets)
        ts, dt, y = sheets[idx], settles[idx], ytms[i]
        t0 = time.perf_counter_ns()
        price_from_yield(ts, dt, y)
        t1 = time.perf_counter_ns()
        price_batch_from_yield([ts], [dt], [y])
        t2 = time.perf_counter_ns()
        prepared_list[idx].price([y])
        t3 = time.perf_counter_ns()
        ref_us.append((t1 - t0) / 1_000.0)
        fast_cold_us.append((t2 - t1) / 1_000.0)
        fast_warm_us.append((t3 - t2) / 1_000.0)

    def _pcts(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        p50, p95, p99 = np.percentile(arr, [50.0, 95.0, 99.0])
        return {
            "p50_us": round(float(p50), 2),
            "p95_us": round(float(p95), 2),
            "p99_us": round(float(p99), 2),
        }

    return {
        "reference_decimal": _pcts(ref_us),
        "fast_cached_batch1": _pcts(fast_cold_us),
        "fast_prepared_reprice": _pcts(fast_warm_us),
    }


def _measure_reference_batch(
    sheets: list[TermSheet],
    settles: list[date],
    ytms: np.ndarray,
) -> float:
    """Time sequential Decimal reference pricing over a batch."""
    t0 = time.perf_counter()
    for ts, dt, y in zip(sheets, settles, ytms, strict=True):
        price_from_yield(ts, dt, float(y))
    return time.perf_counter() - t0


def _bench_batch_size(
    size: int,
    sheets_pool: list[TermSheet],
    settles_pool: list[date],
    *,
    measure_ref: bool,
) -> dict[str, object]:
    """Measure fast warm E2E, chunked reprice, memory, and optional reference speedup."""
    k = len(sheets_pool)
    sheets = [sheets_pool[i % k] for i in range(size)]
    settles = [settles_pool[i % k] for i in range(size)]
    ytms = np.array([0.02 + 0.0001 * (i % 800) for i in range(size)], dtype=np.float64)
    chunk = 50_000
    clear_fast_caches()
    tracemalloc.start()
    t0 = time.perf_counter()
    res_e2e = price_batch_from_yield(sheets, settles, ytms)
    t_cold_e2e = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    prep_chunks = [
        prepare_batch(sheets[s : s + chunk], settles[s : s + chunk])
        for s in range(0, size, chunk)
    ]
    t1 = time.perf_counter()
    for idx, prep in enumerate(prep_chunks):
        s = idx * chunk
        prep.price(ytms[s : min(s + chunk, size)])
    t_reprice = time.perf_counter() - t1

    t2 = time.perf_counter()
    price_batch_from_yield(sheets, settles, ytms)
    t_warm_e2e = time.perf_counter() - t2
    entry: dict[str, object] = {
        "size": size,
        "cold_e2e_seconds": round(t_cold_e2e, 6),
        "warm_e2e_seconds": round(t_warm_e2e, 6),
        "reprice_seconds": round(t_reprice, 6),
        "warm_e2e_bonds_per_sec": round(size / max(t_warm_e2e, 1e-9), 1),
        "reprice_bonds_per_sec": round(size / max(t_reprice, 1e-9), 1),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "checksum_clean_sum": round(float(np.sum(res_e2e.clean_price)), 4),
    }
    if measure_ref:
        t_ref = _measure_reference_batch(sheets, settles, ytms)
        entry["reference_seconds"] = round(t_ref, 6)
        entry["speedup_warm_e2e"] = round(t_ref / max(t_warm_e2e, 1e-9), 1)
        entry["speedup_reprice"] = round(t_ref / max(t_reprice, 1e-9), 1)
    return entry


def _format_markdown(report: dict[str, object]) -> str:
    """Format benchmark JSON report into a human-readable Markdown summary."""
    env = report["environment"]
    lat = report["single_bond_latency"]
    batches = report["batch_throughput"]
    assert isinstance(env, dict) and isinstance(lat, dict) and isinstance(batches, list)
    lines = [
        "# BondForge Benchmark Results",
        "",
        "## Environment",
        f"- **Execution Target**: {env.get('execution_target', 'host')}",
        f"- **OS**: {env['os']}",
        f"- **CPU**: {env['cpu']} ({env['cpu_count']} cores, {env['machine']})",
        f"- **Harness Threads**: {env.get('harness_threads', 1)}",
        f"- **Python**: {env['python_version']}",
        f"- **NumPy**: {env['numpy_version']}",
        f"- **Seed**: {env['seed']}",
        "",
        "## Generator & Metric Assumptions",
        "- **Templates**: 100 distinct term sheets cycled across batch sizes (64 for single-bond)",
        "- **Parameter Ranges**: `face_value=1000`, `coupon_rate` in `[0.04, 0.09]`, "
        "`frequencies` in `{1, 2, 4, 12}`, 5 day counts (excl. ISDA), `maturity` 2-9 years",
        "- **Yield Ranges**: `[0.01, 0.12]` (single-bond); `[0.02, 0.0999]` (batch)",
        "",
        "## Single-Bond Latency (microseconds)",
        "",
        "| Engine | p50 (us) | p95 (us) | p99 (us) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, vals in lat.items():
        lines.append(f"| {name} | {vals['p50_us']} | {vals['p95_us']} | {vals['p99_us']} |")
    lines.extend(
        [
            "",
            "## Batch Throughput & Memory",
            "",
            "| Bonds | Warm E2E (s) | Warm E2E (bonds/s) | Reprice (s) "
            "| Reprice (bonds/s) | Peak Mem (MB) | Ref Speedup |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in batches:
        spd = (
            f"{row['speedup_warm_e2e']}x (reprice {row['speedup_reprice']}x)"
            if "speedup_warm_e2e" in row
            else "-"
        )
        lines.append(
            f"| {row['size']:,} | {row['warm_e2e_seconds']} "
            f"| {row['warm_e2e_bonds_per_sec']:,.1f} | {row['reprice_seconds']} "
            f"| {row['reprice_bonds_per_sec']:,.1f} | {row['peak_memory_mb']} | {spd} |"
        )
    return "\n".join(lines) + "\n"


def run_benchmark_suite(mode: str = "full", write_docs: bool = True) -> dict[str, object]:
    """Execute the full or quick benchmark suite and optionally persist docs/benchmarks.*."""
    sheets_pool, settles_pool = _build_templates(100, _SEED)
    if mode == "quick":
        n_single = 150
        sizes = (1_000, 10_000)
    else:
        n_single = 1_000
        sizes = (1_000, 100_000, 1_000_000)
    report: dict[str, object] = {
        "mode": mode,
        "environment": _collect_environment(),
        "data_assumptions": _collect_data_assumptions(n_single),
        "single_bond_latency": _bench_single_latency(n_single),
        "batch_throughput": [
            _bench_batch_size(sz, sheets_pool, settles_pool, measure_ref=(sz == 1_000))
            for sz in sizes
        ],
    }
    md_text = _format_markdown(report)
    if write_docs:
        docs_dir = REPO_ROOT / "docs"
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "benchmarks.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (docs_dir / "benchmarks.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for bench/run_bench.py."""
    parser = argparse.ArgumentParser(description="Run BondForge performance benchmarks.")
    parser.add_argument("--mode", choices=("full", "quick"), default="full")
    parser.add_argument("--no-write", action="store_true", help="Do not write docs/benchmarks.*")
    args = parser.parse_args(argv)
    run_benchmark_suite(mode=args.mode, write_docs=not args.no_write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
