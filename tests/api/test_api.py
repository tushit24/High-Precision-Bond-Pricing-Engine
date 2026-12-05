"""API integration tests using FastAPI TestClient."""

from __future__ import annotations

import importlib
from decimal import Decimal

import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from bondforge.api import create_app  # noqa: E402


def _sample_term_sheet(**overrides: object) -> dict[str, object]:
    """Return a valid JSON-serializable TermSheet payload."""
    payload: dict[str, object] = {
        "face_value": "1000",
        "coupon_rate": "0.06",
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
        "issue_date": "2025-01-15",
        "maturity_date": "2030-01-15",
        "business_day_convention": "unadjusted",
        "calendar": "weekend",
        "eom": False,
        "ex_coupon_days": 0,
        "settlement_lag_days": 2,
    }
    payload.update(overrides)
    return payload


def test_ui_homepage_served_offline() -> None:
    """GET / serves the offline single-page HTML UI without external CDN links."""
    client = TestClient(create_app())
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "BondForge" in resp.text
    assert 'id="bond-form"' in resp.text
    assert 'id="schedule-body"' in resp.text
    assert 'id="py-canvas"' in resp.text
    assert 'id="batch-file"' in resp.text
    assert 'id="batch-input"' in resp.text
    assert 'id="btn-run-batch"' in resp.text
    assert "http://" not in resp.text
    assert "https://" not in resp.text


def test_health_endpoint() -> None:
    """GET /health returns service status metadata."""
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "service": "bondforge", "version": "0.1.0"}


def test_price_and_yield_round_trip_endpoints() -> None:
    """POST /price and POST /yield round-trip cleanly and include risk metrics."""
    client = TestClient(create_app())
    ts = _sample_term_sheet()
    price_resp = client.post(
        "/price",
        json={"term_sheet": ts, "settlement_date": "2025-04-15", "ytm": "0.055"},
    )
    assert price_resp.status_code == 200
    pdata = price_resp.json()
    assert Decimal(pdata["clean_price"]) > Decimal("1000")
    assert pdata["risk"] is not None
    assert Decimal(pdata["risk"]["modified_duration"]) > Decimal("0")
    assert Decimal(pdata["risk"]["price_yield_elasticity"]) < Decimal("0")

    yield_resp = client.post(
        "/yield",
        json={
            "term_sheet": ts,
            "settlement_date": "2025-04-15",
            "clean_price": pdata["clean_price"],
        },
    )
    assert yield_resp.status_code == 200
    ydata = yield_resp.json()
    assert abs(Decimal(ydata["ytm"]) - Decimal("0.055")) < Decimal("1e-11")


def test_price_with_curve_and_z_spread() -> None:
    """POST /price supports zero-curve discounting with Z-spread."""
    client = TestClient(create_app())
    resp = client.post(
        "/price",
        json={
            "term_sheet": _sample_term_sheet(),
            "settlement_date": "2025-04-15",
            "curve": {
                "points": [["1.0", "0.045"], ["5.0", "0.055"]],
                "interpolation": "linear_zero",
                "compounding": "continuous",
                "day_count": "ACT/365F",
            },
            "z_spread": "0.01",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["risk"] is None
    assert Decimal(data["dirty_price"]) > Decimal("0")


def test_batch_schedule_and_elasticity_endpoints() -> None:
    """POST /batch, /schedule, and /elasticity return structured analytical results."""
    client = TestClient(create_app())
    ts = _sample_term_sheet()

    batch_resp = client.post(
        "/batch",
        json={
            "items": [
                {"term_sheet": ts, "settlement_date": "2025-04-15", "ytm": 0.055},
                {
                    "term_sheet": _sample_term_sheet(frequency=0, coupon_rate="0"),
                    "settlement_date": "2025-04-15",
                    "ytm": 0.06,
                },
            ]
        },
    )
    assert batch_resp.status_code == 200
    bdata = batch_resp.json()
    assert bdata["count"] == 2
    assert len(bdata["results"]) == 2

    sched_resp = client.post(
        "/schedule",
        json={"term_sheet": ts, "settlement_date": "2025-04-15"},
    )
    assert sched_resp.status_code == 200
    sdata = sched_resp.json()
    assert len(sdata["periods"]) == 10
    assert Decimal(sdata["total_principal"]) == Decimal("1000")
    assert Decimal(sdata["accrued_interest"]) > Decimal("0")

    py_elast = client.post(
        "/elasticity",
        json={"term_sheet": ts, "settlement_date": "2025-04-15", "ytm": "0.05"},
    )
    assert py_elast.status_code == 200
    assert py_elast.json()["mode"] == "price_yield"

    dem_elast = client.post(
        "/elasticity",
        json={
            "prices": [80.0, 90.0, 100.0, 110.0, 120.0],
            "quantities": [150.0, 120.0, 100.0, 84.0, 72.0],
            "n_boot": 200,
            "seed": 42,
        },
    )
    assert dem_elast.status_code == 200
    ddata = dem_elast.json()
    assert ddata["mode"] == "demand"
    assert ddata["classification"] == "elastic"
    assert ddata["ci_low"] < float(ddata["elasticity"]) < ddata["ci_high"]


def test_batch_per_row_errors_and_envelope_validation() -> None:
    """POST /batch returns valid rows + per-row {index, id, error}, rejecting bad envelopes."""
    client = TestClient(create_app())
    valid_a = {
        "id": "par-100",
        "term_sheet": _sample_term_sheet(
            face_value="100",
            coupon_rate="0.10",
            frequency=2,
            day_count="30/360 US",
            issue_date="2024-01-15",
            maturity_date="2030-01-15",
            business_day_convention="unadjusted",
            calendar="weekend",
        ),
        "settlement_date": "2025-01-15",
        "ytm": 0.10,
    }
    bad_maturity = {
        "id": "bad-maturity-row",
        "term_sheet": _sample_term_sheet(
            issue_date="2025-01-15",
            maturity_date="2020-01-01",
        ),
        "settlement_date": "2025-04-15",
        "ytm": 0.05,
    }
    bad_domain = {
        "id": "after-maturity-row",
        "term_sheet": _sample_term_sheet(),
        "settlement_date": "2035-01-15",
        "ytm": 0.05,
    }
    resp = client.post("/batch", json={"items": [valid_a, bad_maturity, bad_domain]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["error_count"] == 2
    assert len(data["results"]) == 1
    assert data["results"][0]["index"] == 0
    assert data["results"][0]["id"] == "par-100"
    assert abs(data["results"][0]["clean_price"] - 100.0) < 1e-9

    assert len(data["errors"]) == 2
    err0 = data["errors"][0]
    assert err0["index"] == 1
    assert err0["id"] == "bad-maturity-row"
    assert "maturity_date" in err0["error"]["message"]
    assert err0["error"]["field"].startswith("term_sheet")
    assert "Traceback" not in resp.text

    err1 = data["errors"][1]
    assert err1["index"] == 2
    assert err1["id"] == "after-maturity-row"
    assert err1["error"]["field"] == "settlement_date"
    assert "maturity_date" in err1["error"]["message"]

    # Envelope errors fail at the request level (422)
    not_list = client.post("/batch", json={"items": "not-a-list"})
    assert not_list.status_code == 422
    assert not_list.json()["error"]["code"] == "validation_error"

    over_limit = client.post("/batch", json={"items": [valid_a] * 10001})
    assert over_limit.status_code == 422
    assert over_limit.json()["error"]["code"] == "validation_error"


def test_structured_error_responses_and_no_stack_trace_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation, domain, convergence, and internal errors never leak stack traces."""
    client = TestClient(create_app(), raise_server_exceptions=False)

    # 422 Pydantic validation error
    bad_ts = client.post(
        "/price",
        json={
            "term_sheet": _sample_term_sheet(maturity_date="2020-01-01"),
            "settlement_date": "2025-04-15",
            "ytm": "0.05",
        },
    )
    assert bad_ts.status_code == 422
    assert bad_ts.json()["error"]["code"] == "validation_error"
    assert "Traceback" not in bad_ts.text

    # 400 domain ValueError (settlement after maturity)
    after_mat = client.post(
        "/price",
        json={
            "term_sheet": _sample_term_sheet(),
            "settlement_date": "2035-01-15",
            "ytm": "0.05",
        },
    )
    assert after_mat.status_code == 400
    assert after_mat.json()["error"]["code"] == "invalid_input"
    assert "Traceback" not in after_mat.text

    # 422 ConvergenceError (yield at maturity)
    at_mat = client.post(
        "/yield",
        json={
            "term_sheet": _sample_term_sheet(),
            "settlement_date": "2030-01-15",
            "clean_price": "1000",
        },
    )
    assert at_mat.status_code == 422
    assert at_mat.json()["error"]["code"] == "convergence_error"

    # 500 internal error masks secret/exception internals
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("SECRET_DB_TOKEN_SHOULD_NEVER_LEAK")

    app_mod = importlib.import_module("bondforge.api.app")
    monkeypatch.setattr(app_mod, "generate_schedule", _boom)
    crash = client.post("/schedule", json={"term_sheet": _sample_term_sheet()})
    assert crash.status_code == 500
    assert crash.json()["error"]["code"] == "internal_error"
    assert "SECRET_DB_TOKEN" not in crash.text
    assert "Traceback" not in crash.text
