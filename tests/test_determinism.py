"""Determinism tests across repeated runs, subprocesses, and batch shuffles."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

from bondforge import TermSheet
from bondforge.curve import ZeroCurve, price_on_curve
from bondforge.elasticity import estimate_demand_elasticity, risk_metrics_from_yield
from bondforge.fast import price_batch_from_yield
from bondforge.reference import price_from_yield
from bondforge.solver import yield_from_price, z_spread_from_price


def _canonical_snapshot() -> bytes:
    """Run all core engines on a representative portfolio and return canonical JSON bytes."""
    ts1 = TermSheet(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count="ACT/ACT ICMA",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
        business_day_convention="following",
        calendar="INDIA",
    )
    ts2 = TermSheet(
        face_value=Decimal("500"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/365F",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
    )
    settle = date(2025, 4, 15)
    bp = price_from_yield(ts1, settle, Decimal("0.055"))
    ytm = yield_from_price(ts1, settle, bp.clean_price)
    risk = risk_metrics_from_yield(ts1, settle, ytm)
    curve = ZeroCurve([(Decimal("1"), Decimal("0.045")), (Decimal("5"), Decimal("0.06"))])
    cp = price_on_curve(ts1, settle, curve)
    zs = z_spread_from_price(ts1, settle, curve, cp.clean_price)
    fast = price_batch_from_yield([ts1, ts2], [settle, settle], [0.055, 0.062])
    demand = estimate_demand_elasticity(
        [90.0, 95.0, 100.0, 105.0, 110.0],
        [120.0, 110.0, 100.0, 92.0, 85.0],
        n_boot=200,
        seed=42,
    )
    payload = {
        "ref_clean": str(bp.clean_price),
        "ref_dirty": str(bp.dirty_price),
        "ref_accrued": str(bp.accrued_interest),
        "solved_ytm": str(ytm),
        "mod_dur": str(risk.modified_duration),
        "convexity": str(risk.convexity),
        "dv01": str(risk.dv01),
        "curve_clean": str(cp.clean_price),
        "z_spread": str(zs),
        "fast_clean": fast.clean_price.tolist(),
        "fast_dirty": fast.dirty_price.tolist(),
        "demand_e": demand.elasticity,
        "demand_ci": [demand.ci_low, demand.ci_high],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def test_byte_identical_json_across_runs() -> None:
    """Repeated in-process runs produce byte-identical canonical JSON."""
    first = _canonical_snapshot()
    for _ in range(3):
        assert _canonical_snapshot() == first


def test_byte_identical_json_across_subprocesses_with_distinct_hash_seeds() -> None:
    """Separate Python processes with different PYTHONHASHSEED give byte-identical output."""
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = (
        f"import sys; sys.path.insert(0, {repo_src!r}); "
        "from tests.test_determinism import _canonical_snapshot; "
        "sys.stdout.buffer.write(_canonical_snapshot())"
    )
    outputs: list[bytes] = []
    for hash_seed in ("1", "424242", "999999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONPATH"] = repo_src
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            check=True,
        )
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1] == outputs[2]


def test_fast_batch_order_independent_across_shuffles() -> None:
    """Shuffling batch rows produces bit-for-bit identical prices after unshuffling."""
    base_sheets = [
        TermSheet(
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.05") + Decimal(i) * Decimal("0.002"),
            frequency=freq,  # type: ignore[arg-type]
            day_count=dc,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2028 + (i % 3), 1, 15),
            ex_coupon_days=7 if i % 4 == 0 else 0,
        )
        for i, (freq, dc) in enumerate(
            [
                (1, "ACT/365F"),
                (2, "ACT/ACT ICMA"),
                (4, "30/360 US"),
                (12, "30E/360"),
                (2, "ACT/ACT ISDA"),
                (1, "ACT/360"),
            ]
            * 10
        )
    ]
    zcb = TermSheet(
        face_value=Decimal("500"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/365F",
        issue_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    sheets = base_sheets + [zcb] * 5
    settles = [date(2025, 4, 10) if i % 2 == 0 else date(2025, 7, 10) for i in range(len(sheets))]
    ytms = [0.03 + 0.001 * i for i in range(len(sheets))]

    baseline = price_batch_from_yield(sheets, settles, ytms)
    base_json = json.dumps(
        {
            "clean": baseline.clean_price.tolist(),
            "dirty": baseline.dirty_price.tolist(),
            "accrued": baseline.accrued_interest.tolist(),
        },
        sort_keys=True,
    ).encode("utf-8")

    rng = random.Random(2026)
    indices = list(range(len(sheets)))
    for _ in range(5):
        rng.shuffle(indices)
        shuf_res = price_batch_from_yield(
            [sheets[k] for k in indices],
            [settles[k] for k in indices],
            [ytms[k] for k in indices],
        )
        inv = np.argsort(indices)
        assert np.array_equal(shuf_res.clean_price[inv], baseline.clean_price)
        assert np.array_equal(shuf_res.dirty_price[inv], baseline.dirty_price)
        assert np.array_equal(shuf_res.accrued_interest[inv], baseline.accrued_interest)
        shuf_json = json.dumps(
            {
                "clean": shuf_res.clean_price[inv].tolist(),
                "dirty": shuf_res.dirty_price[inv].tolist(),
                "accrued": shuf_res.accrued_interest[inv].tolist(),
            },
            sort_keys=True,
        ).encode("utf-8")
        assert shuf_json == base_json
