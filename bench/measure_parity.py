"""Seeded empirical parity measurement: fast-vs-reference (100k bonds) and QuantLib-vs-reference."""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from datetime import date, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from bondforge import TermSheet  # noqa: E402
from bondforge.decimal_ctx import BONDFORGE_CONTEXT  # noqa: E402
from bondforge.fast import clear_fast_caches, price_batch_from_yield  # noqa: E402
from bondforge.reference import price_from_yield  # noqa: E402
from bondforge.reference.pricer import _discount_flows, build_remaining_flows  # noqa: E402
from bondforge.schedule import accrued_interest, generate_schedule  # noqa: E402

_SEED = 20261204
_DAY_COUNTS = ("ACT/360", "ACT/365F", "30/360 US", "30E/360", "ACT/ACT ISDA", "ACT/ACT ICMA")
_BDCS = ("unadjusted", "following", "modified_following", "preceding")
_CALENDARS = ("weekend", "INDIA", "none")
_FREQS = (0, 1, 2, 4, 12)


def _random_term_sheet(rng: random.Random) -> tuple[TermSheet, date]:
    """Generate a random valid TermSheet across all conventions and optional schedules."""
    freq = rng.choice(_FREQS)
    issue = date(2020, 1, 1) + timedelta(days=rng.randint(0, 2000))
    tenor_days = rng.randint(45, 3650)
    maturity = issue + timedelta(days=tenor_days)
    face = Decimal(rng.choice([100, 1000]))
    coupon = Decimal("0") if freq == 0 else Decimal(rng.randint(0, 1200)) / Decimal("10000")

    first_cpn: date | None = None
    if freq != 0 and tenor_days > 90 and rng.random() < 0.25:
        first_cpn = issue + timedelta(days=rng.randint(20, tenor_days - 1))

    amort: list[tuple[date, Decimal]] | None = None
    if tenor_days >= 20 and rng.random() < 0.25:
        n_steps = rng.randint(2, 4)
        offsets = sorted(rng.sample(range(1, tenor_days), n_steps - 1))
        dates = [issue + timedelta(days=o) for o in offsets] + [maturity]
        weights = [rng.randint(1, 20) for _ in range(n_steps)]
        total_w = Decimal(sum(weights))
        fracs = [Decimal(w) / total_w for w in weights[:-1]]
        fracs.append(Decimal("1") - sum(fracs))
        amort = list(zip(dates, fracs, strict=True))

    step_up: list[tuple[date, Decimal]] | None = None
    if freq != 0 and tenor_days >= 20 and rng.random() < 0.25:
        n_steps = rng.randint(1, 3)
        offsets = sorted(rng.sample(range(1, tenor_days), n_steps))
        step_up = [
            (issue + timedelta(days=o), Decimal(rng.randint(0, 1200)) / Decimal("10000"))
            for o in offsets
        ]

    ex_days = rng.randint(1, min(14, tenor_days - 1)) if (freq != 0 and rng.random() < 0.2) else 0
    ts = TermSheet(
        face_value=face,
        coupon_rate=coupon,
        frequency=freq,  # type: ignore[arg-type]
        day_count=rng.choice(_DAY_COUNTS),
        issue_date=issue,
        first_coupon_date=first_cpn,
        maturity_date=maturity,
        business_day_convention=rng.choice(_BDCS),
        calendar=rng.choice(_CALENDARS),
        eom=rng.random() < 0.3,
        amortization_schedule=amort,
        step_up_schedule=step_up,
        ex_coupon_days=ex_days,
        settlement_lag_days=rng.randint(0, 3),
    )
    settle_offset = 0 if rng.random() < 0.05 else rng.randint(0, tenor_days)
    return ts, issue + timedelta(days=settle_offset)


def measure_fast_vs_reference(
    num_templates: int = 2_500,
    yields_per_template: int = 40,
    seed: int = _SEED,
) -> dict[str, object]:
    """Measure max and p99.9 |fast - reference| errors per 100 face across 100k bonds."""
    clear_fast_caches()
    rng = random.Random(seed)
    templates = [_random_term_sheet(rng) for _ in range(num_templates)]
    total = num_templates * yields_per_template

    sheets: list[TermSheet] = []
    settles: list[date] = []
    ytms: list[float] = []
    ref_clean_pct = np.empty(total, dtype=np.float64)
    ref_dirty_pct = np.empty(total, dtype=np.float64)
    ref_acc_pct = np.empty(total, dtype=np.float64)

    idx = 0
    with localcontext(BONDFORGE_CONTEXT):
        for ts, settle in templates:
            sched = generate_schedule(ts)
            at_maturity = settle == ts.maturity_date
            flows, eff_freq = (
                ([], 2) if at_maturity else build_remaining_flows(ts, settle, sched)
            )
            use_simple = (
                ts.frequency > 0 and len(flows) == 1 and flows[0].period_exponent <= Decimal("1")
            )
            acc = Decimal("0") if at_maturity else accrued_interest(ts, settle, schedule=sched)
            scale = Decimal("100") / ts.face_value
            acc_pct_f = float(acc * scale)
            for _ in range(yields_per_template):
                y_val = round(rng.uniform(-0.15, 0.50), 6)
                dirty_dec = (
                    Decimal("0")
                    if at_maturity
                    else _discount_flows(flows, eff_freq, use_simple, Decimal(str(y_val)))
                )
                clean_dec = dirty_dec - acc
                sheets.append(ts)
                settles.append(settle)
                ytms.append(y_val)
                ref_dirty_pct[idx] = float(dirty_dec * scale)
                ref_clean_pct[idx] = float(clean_dec * scale)
                ref_acc_pct[idx] = acc_pct_f
                idx += 1

    fast_res = price_batch_from_yield(sheets, settles, ytms)
    clean_err = np.abs(fast_res.clean_pct - ref_clean_pct)
    dirty_err = np.abs(fast_res.dirty_pct - ref_dirty_pct)
    faces = np.asarray([float(ts.face_value) for ts in sheets], dtype=np.float64)
    acc_err = np.abs(fast_res.accrued_interest * (100.0 / faces) - ref_acc_pct)

    return {
        "seed": seed,
        "n_bonds": total,
        "n_distinct_term_sheets": num_templates,
        "yields_per_term_sheet": yields_per_template,
        "yield_range": [-0.15, 0.50],
        "unit": "absolute_error_per_100_face",
        "clean_error_per_100_face": {
            "max": float(np.max(clean_err)),
            "p99_9": float(np.percentile(clean_err, 99.9)),
        },
        "dirty_error_per_100_face": {
            "max": float(np.max(dirty_err)),
            "p99_9": float(np.percentile(dirty_err, 99.9)),
        },
        "accrued_error_per_100_face": {
            "max": float(np.max(acc_err)),
            "p99_9": float(np.percentile(acc_err, 99.9)),
        },
    }


def measure_quantlib_vs_reference() -> dict[str, object]:
    """Measure max |QuantLib - reference| price difference across supported conventions."""
    try:
        ql = importlib.import_module("QuantLib")
    except ImportError:
        return {
            "available": False,
            "reason": "QuantLib is an optional dev dependency and is not installed.",
        }

    def _to_ql_date(dt: date) -> object:
        return ql.Date(dt.day, dt.month, dt.year)

    ql_freqs = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
    ql_bdcs = {
        "unadjusted": ql.Unadjusted,
        "following": ql.Following,
        "modified_following": ql.ModifiedFollowing,
        "preceding": ql.Preceding,
    }

    def _ql_dc(name: str, sched: object | None = None) -> object:
        if name == "30/360 US":
            return ql.Thirty360(ql.Thirty360.USA)
        if name == "30E/360":
            return ql.Thirty360(ql.Thirty360.European)
        if name == "ACT/ACT ICMA":
            return (
                ql.ActualActual(ql.ActualActual.ISMA, sched)
                if sched is not None
                else ql.ActualActual(ql.ActualActual.ISMA)
            )
        if name == "ACT/365F":
            return ql.Actual365Fixed()
        raise ValueError(f"Unsupported QuantLib day_count: {name}")

    fixed_cases: list[tuple[TermSheet, date, float]] = []
    for day_count in ("30/360 US", "30E/360", "ACT/ACT ICMA"):
        for freq in (1, 2, 4, 12):
            ts = TermSheet(
                face_value=Decimal("1000"),
                coupon_rate=Decimal("0.0625"),
                frequency=freq,  # type: ignore[arg-type]
                day_count=day_count,
                issue_date=date(2024, 1, 15),
                maturity_date=date(2029, 1, 15),
                business_day_convention="unadjusted",
                calendar="weekend",
                eom=False,
            )
            for settle, ytm in (
                (date(2025, 4, 10), 0.054),
                (date(2026, 7, 15), 0.025),
                (date(2028, 10, 18), 0.085),
            ):
                fixed_cases.append((ts, settle, ytm))

    # Special features: final partial period, short stub + EOM, ex-coupon.
    fixed_cases.extend(
        [
            (
                TermSheet(
                    face_value=Decimal("100"),
                    coupon_rate=Decimal("0.06"),
                    frequency=2,
                    day_count="ACT/ACT ICMA",
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2025, 7, 15),
                    business_day_convention="unadjusted",
                    calendar="weekend",
                ),
                date(2025, 4, 20),
                0.075,
            ),
            (
                TermSheet(
                    face_value=Decimal("100"),
                    coupon_rate=Decimal("0.055"),
                    frequency=2,
                    day_count="ACT/ACT ICMA",
                    issue_date=date(2024, 10, 15),
                    first_coupon_date=date(2025, 2, 28),
                    maturity_date=date(2028, 2, 29),
                    business_day_convention="unadjusted",
                    calendar="weekend",
                    eom=True,
                ),
                date(2024, 12, 1),
                0.048,
            ),
            (
                TermSheet(
                    face_value=Decimal("100"),
                    coupon_rate=Decimal("0.07"),
                    frequency=2,
                    day_count="ACT/ACT ICMA",
                    issue_date=date(2025, 1, 15),
                    maturity_date=date(2027, 1, 15),
                    business_day_convention="unadjusted",
                    calendar="weekend",
                    ex_coupon_days=7,
                ),
                date(2025, 7, 10),
                0.062,
            ),
        ]
    )

    clean_diffs: list[float] = []
    dirty_diffs: list[float] = []
    for ts, settle, ytm in fixed_cases:
        ql_settle = _to_ql_date(settle)
        ql.Settings.instance().evaluationDate = ql_settle
        cal = ql.WeekendsOnly()
        first_cpn = _to_ql_date(ts.first_coupon_date) if ts.first_coupon_date else ql.Date()
        ql_sched = ql.Schedule(
            _to_ql_date(ts.issue_date),
            _to_ql_date(ts.maturity_date),
            ql.Period(ql_freqs[ts.frequency]),
            cal,
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            ts.eom,
            first_cpn,
        )
        dc = _ql_dc(ts.day_count, ql_sched)
        ex_period = ql.Period(ts.ex_coupon_days, ql.Days) if ts.ex_coupon_days > 0 else ql.Period()
        ql_bond = ql.FixedRateBond(
            0,
            float(ts.face_value),
            ql_sched,
            [float(ts.coupon_rate)],
            dc,
            ql_bdcs[ts.business_day_convention],
            100.0,
            _to_ql_date(ts.issue_date),
            cal,
            ex_period,
            ql.NullCalendar(),
            ql.Unadjusted,
        )
        ql_clean = ql_bond.cleanPrice(
            ytm, dc, ql.CompoundedThenSimple, ql_freqs[ts.frequency], ql_settle
        )
        ql_dirty = ql_bond.dirtyPrice(
            ytm, dc, ql.CompoundedThenSimple, ql_freqs[ts.frequency], ql_settle
        )
        bf = price_from_yield(ts, settle, ytm)
        clean_diffs.append(abs(float(bf.clean_pct) - ql_clean))
        dirty_diffs.append(abs(float(bf.dirty_pct) - ql_dirty))

    # Zero-coupon bond under semiannual compounding (ACT/365F).
    zero_ts = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/365F",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        business_day_convention="unadjusted",
        calendar="weekend",
    )
    zero_settle = date(2026, 3, 1)
    ql_zero_settle = _to_ql_date(zero_settle)
    ql.Settings.instance().evaluationDate = ql_zero_settle
    ql_zero = ql.ZeroCouponBond(
        0,
        ql.NullCalendar(),
        float(zero_ts.face_value),
        _to_ql_date(zero_ts.maturity_date),
        ql.Unadjusted,
    )
    for ytm in (0.04, 0.058, 0.085):
        ql_c = ql_zero.cleanPrice(
            ytm, ql.Actual365Fixed(), ql.Compounded, ql.Semiannual, ql_zero_settle
        )
        ql_d = ql_zero.dirtyPrice(
            ytm, ql.Actual365Fixed(), ql.Compounded, ql.Semiannual, ql_zero_settle
        )
        bf_z = price_from_yield(zero_ts, zero_settle, ytm)
        clean_diffs.append(abs(float(bf_z.clean_pct) - ql_c))
        dirty_diffs.append(abs(float(bf_z.dirty_pct) - ql_d))

    return {
        "available": True,
        "quantlib_version": str(ql.__version__),
        "n_cases": len(clean_diffs),
        "unit": "absolute_difference_per_100_face",
        "conventions_compared": {
            "fixed_coupon_day_counts": ["30/360 US", "30E/360", "ACT/ACT ICMA"],
            "zero_coupon_day_counts": ["ACT/365F"],
            "frequencies": [0, 1, 2, 4, 12],
            "business_day_conventions": ["unadjusted"],
            "calendar": "weekend",
            "features": [
                "fixed_bullet",
                "final_partial_period",
                "eom_short_stub",
                "ex_coupon",
                "zero_coupon",
            ],
            "compounding": "CompoundedThenSimple (fixed); Compounded/Semiannual (zero)",
            "excluded_conventions_note": (
                "Excludes fixed-coupon ACT/360, ACT/365F, ACT/ACT ISDA and rolled BDCs "
                "(following/modified_following/preceding) where QuantLib discounts from adjusted "
                "payment dates rather than unadjusted street-convention period indices."
            ),
        },
        "max_abs_clean_diff_per_100_face": max(clean_diffs),
        "max_abs_dirty_diff_per_100_face": max(dirty_diffs),
    }


def main() -> int:
    """Measure parity metrics and write docs/parity_results.json."""
    parser = argparse.ArgumentParser(
        description="Measure BondForge fast/reference/QuantLib parity."
    )
    parser.add_argument("--seed", type=int, default=_SEED)
    args = parser.parse_args()

    report = {
        "fast_vs_reference_100k": measure_fast_vs_reference(seed=args.seed),
        "quantlib_vs_reference": measure_quantlib_vs_reference(),
    }
    out_path = REPO_ROOT / "docs" / "parity_results.json"
    out_path.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
