"""Command-line interface for BondForge pricing, yield solving, schedules, and benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

from bondforge.conventions import day_count_fraction
from bondforge.elasticity import price_yield_elasticity, risk_metrics_from_yield
from bondforge.fast import clear_fast_caches, prepare_batch, price_batch_from_yield
from bondforge.models import TermSheet
from bondforge.reference import price_from_yield
from bondforge.schedule import accrued_interest, generate_schedule
from bondforge.solver import yield_from_price


def _load_term_sheet_file(path: Path) -> tuple[TermSheet, date | None]:
    """Load a TermSheet (and optional settlement_date) from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "term_sheet" in raw:
        ts = TermSheet.model_validate(raw["term_sheet"])
        raw_settle = raw.get("settlement_date")
        settle = date.fromisoformat(str(raw_settle)) if raw_settle else None
        return ts, settle
    return TermSheet.model_validate(raw), None


def _resolve_settlement(arg_val: str | None, file_val: date | None, ts: TermSheet) -> date:
    """Resolve settlement date from CLI flag, JSON metadata, or issue_date fallback."""
    if arg_val is not None:
        return date.fromisoformat(arg_val)
    if file_val is not None:
        return file_val
    return ts.issue_date


def _cmd_price(args: argparse.Namespace) -> int:
    """Handle `bondforge price` subcommand."""
    ts, file_settle = _load_term_sheet_file(Path(args.term_sheet))
    settle = _resolve_settlement(args.settlement, file_settle, ts)
    ytm = Decimal(args.ytm)
    sched = generate_schedule(ts)
    bp = price_from_yield(ts, settle, ytm, schedule=sched)
    risk = risk_metrics_from_yield(ts, settle, ytm, schedule=sched)
    elast = price_yield_elasticity(ts, settle, ytm, schedule=sched)
    out = {
        "settlement_date": settle.isoformat(),
        "ytm": str(ytm),
        "clean_price": str(bp.clean_price),
        "dirty_price": str(bp.dirty_price),
        "accrued_interest": str(bp.accrued_interest),
        "clean_pct": str(bp.clean_pct),
        "dirty_pct": str(bp.dirty_pct),
        "macaulay_duration": str(risk.macaulay_duration),
        "modified_duration": str(risk.modified_duration),
        "convexity": str(risk.convexity),
        "dv01": str(risk.dv01),
        "price_yield_elasticity": str(elast.elasticity),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    """Handle `bondforge yield` subcommand."""
    ts, file_settle = _load_term_sheet_file(Path(args.term_sheet))
    settle = _resolve_settlement(args.settlement, file_settle, ts)
    sched = generate_schedule(ts)
    ytm = yield_from_price(
        ts,
        settle,
        clean_price=args.clean_price,
        dirty_price=args.dirty_price,
        schedule=sched,
    )
    risk = risk_metrics_from_yield(ts, settle, ytm, schedule=sched)
    out = {
        "settlement_date": settle.isoformat(),
        "ytm": str(ytm),
        "modified_duration": str(risk.modified_duration),
        "convexity": str(risk.convexity),
        "dv01": str(risk.dv01),
    }
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    """Handle `bondforge schedule` subcommand."""
    ts, file_settle = _load_term_sheet_file(Path(args.term_sheet))
    sched = generate_schedule(ts)
    settle = date.fromisoformat(args.settlement) if args.settlement else file_settle
    rows = []
    for p in sched:
        dcf = (
            Decimal("0")
            if p.coupon_rate == Decimal("0")
            else day_count_fraction(
                ts.day_count,
                p.accrual_start,
                p.accrual_end,
                ref_start=p.ref_start,
                ref_end=p.ref_end,
                frequency=ts.frequency,
            )
        )
        cpn_amt = p.outstanding_principal * p.coupon_rate * dcf
        rows.append(
            {
                "accrual_start": p.accrual_start.isoformat(),
                "accrual_end": p.accrual_end.isoformat(),
                "payment_date": p.payment_date.isoformat(),
                "coupon_rate": str(p.coupon_rate),
                "coupon_amount": str(cpn_amt),
                "principal_repayment": str(p.principal_repayment),
                "outstanding_principal": str(p.outstanding_principal),
                "is_stub": p.is_stub,
            }
        )
    out: dict[str, object] = {
        "periods": rows,
        "total_principal": str(sum((p.principal_repayment for p in sched), Decimal("0"))),
    }
    if settle is not None:
        out["accrued_interest"] = str(accrued_interest(ts, settle, schedule=sched))
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _run_benchmark(count: int) -> dict[str, object]:
    """Benchmark cold/warm batch pricing and precomputed yield repricing."""
    clear_fast_caches()
    templates = [
        TermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05") + Decimal(i) * Decimal("0.0025"),
            frequency=2,
            day_count="ACT/ACT ICMA",
            issue_date=date(2024, 1, 15),
            maturity_date=date(2029 + (i % 5), 1, 15),
        )
        for i in range(20)
    ]
    sheets = [templates[i % len(templates)] for i in range(count)]
    settle = date(2025, 4, 15)
    ytms = [0.03 + 0.00001 * (i % 500) for i in range(count)]

    t0 = time.perf_counter()
    price_batch_from_yield(sheets, settle, ytms)
    cold_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    prepared = prepare_batch(sheets, settle)
    warm_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    prepared.price(ytms)
    reprice_sec = time.perf_counter() - t2
    return {
        "count": count,
        "cold_seconds": round(cold_sec, 6),
        "warm_prepare_seconds": round(warm_sec, 6),
        "reprice_seconds": round(reprice_sec, 6),
        "reprice_bonds_per_sec": round(count / max(reprice_sec, 1e-9), 1),
    }


def _cmd_bench(args: argparse.Namespace) -> int:
    """Handle `bondforge bench` subcommand."""
    print(json.dumps(_run_benchmark(args.count), indent=2, sort_keys=True))
    return 0


def _load_sample_portfolio() -> list[tuple[str, TermSheet, date, Decimal]]:
    """Load sample portfolio from data/sample_portfolio.json."""
    sample_path = Path(__file__).resolve().parents[3] / "data" / "sample_portfolio.json"
    raw = json.loads(sample_path.read_text(encoding="utf-8"))
    entries = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
    items: list[tuple[str, TermSheet, date, Decimal]] = []
    for entry in entries:
        items.append(
            (
                str(entry.get("id") or entry["name"]),
                TermSheet.model_validate(entry["term_sheet"]),
                date.fromisoformat(str(entry["settlement_date"])),
                Decimal(str(entry["ytm"])),
            )
        )
    return items


def _run_e2e_checks(
    portfolio: list[tuple[str, TermSheet, date, Decimal]],
) -> tuple[list[dict[str, str]], bool, float]:
    """Run sample pricing, core invariants, and fast-vs-reference parity checks."""
    sampled: list[dict[str, str]] = []
    all_ok = True
    max_parity_err = 0.0
    sheets = [item[1] for item in portfolio]
    settles = [item[2] for item in portfolio]
    ytms_f = [float(item[3]) for item in portfolio]
    fast = price_batch_from_yield(sheets, settles, ytms_f)

    for idx, (name, ts, settle, ytm) in enumerate(portfolio):
        sched = generate_schedule(ts)
        bp = price_from_yield(ts, settle, ytm, schedule=sched)
        solved_y = yield_from_price(ts, settle, bp.clean_price, schedule=sched)
        risk = risk_metrics_from_yield(ts, settle, ytm, schedule=sched)
        bp_up = price_from_yield(ts, settle, ytm + Decimal("0.01"), schedule=sched)
        parity_err = abs(float(bp.clean_price) - float(fast.clean_price[idx]))
        max_parity_err = max(max_parity_err, parity_err)
        principal_ok = sum((p.principal_repayment for p in sched), Decimal("0")) == ts.face_value
        round_trip_ok = abs(solved_y - ytm) < Decimal("1e-11")
        monotone_ok = bp.dirty_price > bp_up.dirty_price
        all_ok = all_ok and principal_ok and round_trip_ok and monotone_ok and parity_err < 1e-9
        sampled.append(
            {
                "name": name,
                "clean_price": str(round(bp.clean_price, 6)),
                "dirty_price": str(round(bp.dirty_price, 6)),
                "accrued": str(round(bp.accrued_interest, 6)),
                "modified_duration": str(round(risk.modified_duration, 4)),
                "dv01": str(round(risk.dv01, 6)),
            }
        )
    return sampled, all_ok, max_parity_err


def _cmd_run(args: argparse.Namespace) -> int:
    """Handle `bondforge run` end-to-end sample pricing, checks, and reduced benchmark."""
    del args
    t_start = time.perf_counter()
    portfolio = _load_sample_portfolio()
    sampled, checks_ok, max_parity_err = _run_e2e_checks(portfolio)
    repo_root = Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from bench.run_bench import run_benchmark_suite

    bench_report = run_benchmark_suite(mode="quick", write_docs=False)
    elapsed = round(time.perf_counter() - t_start, 3)
    summary = {
        "status": "PASS" if checks_ok else "FAIL",
        "elapsed_seconds": elapsed,
        "sample_pricing": sampled,
        "invariants_passed": checks_ok,
        "max_fast_vs_ref_error": max_parity_err,
        "benchmark_mode": bench_report["mode"],
        "batch_throughput": bench_report["batch_throughput"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if checks_ok else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    """Handle `bondforge serve` subcommand."""
    import uvicorn

    uvicorn.run("bondforge.api:app", host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the BondForge CLI argument parser."""
    parser = argparse.ArgumentParser(prog="bondforge", description="BondForge CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a bond term sheet from YTM")
    p_price.add_argument("term_sheet", help="Path to term sheet JSON file")
    p_price.add_argument("--yield", dest="ytm", required=True, help="Annual yield-to-maturity")
    p_price.add_argument("--settlement", default=None, help="Settlement date (YYYY-MM-DD)")
    p_price.set_defaults(func=_cmd_price)

    p_yield = sub.add_parser("yield", help="Solve YTM from clean or dirty price")
    p_yield.add_argument("term_sheet", help="Path to term sheet JSON file")
    grp = p_yield.add_mutually_exclusive_group(required=True)
    grp.add_argument("--clean-price", default=None, help="Target clean price")
    grp.add_argument("--dirty-price", default=None, help="Target dirty price")
    p_yield.add_argument("--settlement", default=None, help="Settlement date (YYYY-MM-DD)")
    p_yield.set_defaults(func=_cmd_yield)

    p_sched = sub.add_parser("schedule", help="Generate bond cash-flow schedule")
    p_sched.add_argument("term_sheet", help="Path to term sheet JSON file")
    p_sched.add_argument("--settlement", default=None, help="Optional settlement date")
    p_sched.set_defaults(func=_cmd_schedule)

    p_bench = sub.add_parser("bench", help="Benchmark vectorized fast pricing")
    p_bench.add_argument("--count", type=int, default=100_000, help="Number of bonds to price")
    p_bench.set_defaults(func=_cmd_bench)

    p_run = sub.add_parser("run", help="Run end-to-end sample pricing, checks, and benchmark")
    p_run.set_defaults(func=_cmd_run)

    p_srv = sub.add_parser("serve", help="Start FastAPI server")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning an integer exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1
