"""Tests for the BondForge CLI entry points."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from bondforge.cli import main


def _write_sample_ts(tmp_path: Path) -> Path:
    """Write a sample term sheet JSON file and return its path."""
    path = tmp_path / "term_sheet.json"
    path.write_text(
        json.dumps(
            {
                "face_value": "1000",
                "coupon_rate": "0.06",
                "frequency": 2,
                "day_count": "ACT/ACT ICMA",
                "issue_date": "2025-01-15",
                "maturity_date": "2030-01-15",
                "business_day_convention": "unadjusted",
                "calendar": "weekend",
            }
        ),
        encoding="utf-8",
    )
    return path


def test_cli_price_yield_schedule_and_bench(
    tmp_path: Path,
    capsys: object,
) -> None:
    """CLI price, yield, schedule, bench, and run commands produce valid JSON."""
    ts_path = _write_sample_ts(tmp_path)

    rc = main(["price", str(ts_path), "--yield", "0.0825", "--settlement", "2025-04-15"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    price_out = json.loads(captured.out)
    assert Decimal(price_out["clean_price"]) < Decimal("1000")
    assert Decimal(price_out["modified_duration"]) > Decimal("0")

    rc_y = main(
        [
            "yield",
            str(ts_path),
            "--clean-price",
            price_out["clean_price"],
            "--settlement",
            "2025-04-15",
        ]
    )
    assert rc_y == 0
    yield_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert abs(Decimal(yield_out["ytm"]) - Decimal("0.0825")) < Decimal("1e-11")

    assert main(["schedule", str(ts_path), "--settlement", "2025-04-15"]) == 0
    sched_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert len(sched_out["periods"]) == 10
    assert Decimal(sched_out["total_principal"]) == Decimal("1000")

    assert main(["bench", "--count", "200"]) == 0
    bench_out = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert bench_out["count"] == 200

    assert main(["run"]) == 0
    raw_out = capsys.readouterr().out  # type: ignore[attr-defined]
    json_start = raw_out.rfind("\n{")
    run_out = json.loads(raw_out[json_start:] if json_start != -1 else raw_out)
    assert run_out["status"] == "PASS"
    assert run_out["invariants_passed"] is True
    assert run_out["benchmark_mode"] == "quick"
    assert len(run_out["sample_pricing"]) == 3


def test_python_m_bondforge_subprocess_and_error_exit(tmp_path: Path) -> None:
    """`python -m bondforge price ... --yield 0.0825` works via subprocess."""
    ts_path = _write_sample_ts(tmp_path)
    repo_src = str(Path(__file__).resolve().parents[2] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src
    proc = subprocess.run(
        [sys.executable, "-m", "bondforge", "price", str(ts_path), "--yield", "0.0825"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    assert data["ytm"] == "0.0825"
    assert Decimal(data["clean_price"]) < Decimal("1000")

    assert main(["price", str(tmp_path / "missing.json"), "--yield", "0.05"]) == 1
