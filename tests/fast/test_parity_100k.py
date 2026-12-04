"""100,000-bond fast-vs-reference parity suite using a seeded deterministic generator."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal, localcontext

import numpy as np

from bondforge import TermSheet
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.fast import clear_fast_caches, price_batch_from_yield
from bondforge.reference.pricer import (
    _discount_flows,
    build_remaining_flows,
    price_from_yield,
)
from bondforge.schedule import accrued_interest, generate_schedule

_DAY_COUNTS = ("ACT/360", "ACT/365F", "30/360 US", "30E/360", "ACT/ACT ISDA", "ACT/ACT ICMA")
_BDCS = ("unadjusted", "following", "modified_following", "preceding")
_CALENDARS = ("weekend", "INDIA", "none")
_FREQS = (0, 1, 2, 4, 12)


def _random_term_sheet(rng: random.Random) -> tuple[TermSheet, date]:
    """Generate a random valid TermSheet covering all conventions and features."""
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
    settle = issue + timedelta(days=settle_offset)
    return ts, settle


def test_fast_vs_reference_parity_100k_bonds() -> None:
    """Fast vectorized engine matches Decimal(34) reference within 1e-9 across 100k bonds."""
    clear_fast_caches()
    rng = random.Random(20261204)
    num_templates = 2_500
    yields_per_template = 40  # 2,500 * 40 = 100,000 priced bonds
    templates = [_random_term_sheet(rng) for _ in range(num_templates)]

    batch_sheets: list[TermSheet] = []
    batch_settles: list[date] = []
    batch_ytms: list[float] = []
    ref_clean = np.empty(num_templates * yields_per_template, dtype=np.float64)
    ref_dirty = np.empty(num_templates * yields_per_template, dtype=np.float64)
    ref_accrued = np.empty(num_templates * yields_per_template, dtype=np.float64)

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
            acc_f = float(acc)
            for _ in range(yields_per_template):
                y_val = round(rng.uniform(-0.15, 0.50), 6)
                y_dec = Decimal(str(y_val))
                if at_maturity:
                    dirty_dec = Decimal("0")
                else:
                    dirty_dec = _discount_flows(flows, eff_freq, use_simple, y_dec)
                clean_dec = dirty_dec - acc
                batch_sheets.append(ts)
                batch_settles.append(settle)
                batch_ytms.append(y_val)
                ref_dirty[idx] = float(dirty_dec)
                ref_clean[idx] = float(clean_dec)
                ref_accrued[idx] = acc_f
                idx += 1

    fast_res = price_batch_from_yield(batch_sheets, batch_settles, batch_ytms)
    assert len(batch_sheets) == 100_000
    assert np.max(np.abs(fast_res.clean_price - ref_clean)) < 1e-9
    assert np.max(np.abs(fast_res.dirty_price - ref_dirty)) < 1e-9
    assert np.max(np.abs(fast_res.accrued_interest - ref_accrued)) < 1e-9


def test_fast_vs_reference_end_to_end_distinct_bonds() -> None:
    """Direct price_from_yield matches fast batch within 1e-9 on 500 unique single bonds."""
    rng = random.Random(999)
    pairs = [_random_term_sheet(rng) for _ in range(500)]
    ytms = [round(rng.uniform(-0.10, 0.40), 6) for _ in range(500)]
    sheets = [p[0] for p in pairs]
    settles = [p[1] for p in pairs]

    fast_res = price_batch_from_yield(sheets, settles, ytms)
    for i, (ts, settle, y) in enumerate(zip(sheets, settles, ytms, strict=True)):
        ref = price_from_yield(ts, settle, y)
        assert abs(fast_res.clean_price[i] - float(ref.clean_price)) < 1e-9
        assert abs(fast_res.dirty_price[i] - float(ref.dirty_price)) < 1e-9
