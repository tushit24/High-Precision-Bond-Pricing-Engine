# BondForge

Deterministic, high-throughput fixed-income bond pricing and risk engine built in Python 3.12.

BondForge pairs a `decimal.Decimal` (`prec=34`, `ROUND_HALF_EVEN`) **reference engine** as the exact source of truth with a **vectorized NumPy `float64` fast engine** sharing a single pluggable convention, calendar, and schedule core.

## Architecture

```mermaid
flowchart TD
    TS["TermSheet (Pydantic v2)"] --> CONV["Pluggable Conventions (Day Count, BDC, JSON Calendars)"]
    CONV --> SCHED["Backward Schedule Generator (Stubs, EOM, Amort, Step-Up, PRINCIPAL_QUANTUM)"]
    SCHED --> REF["Reference Engine (Decimal prec=34, ROUND_HALF_EVEN)"]
    SCHED --> CACHE["Per-TermSheet Cache (Schedules & Cycle Flows)"]
    CACHE --> FAST["Fast Engine (Vectorized NumPy float64, 50k Chunks)"]
    REF --> SOLVER["Solvers (Bracketed Newton-Bisection YTM & Z-Spread)"]
    REF --> RISK["Analytics (Duration, Convexity, DV01, Price-Yield & Huber Demand Elasticity)"]
    REF --> CURVE["ZeroCurve (linear_zero / log_linear_df)"]
    SOLVER --> API["FastAPI Service + Offline Canvas UI (/)"]
    FAST --> API
    RISK --> API
    CURVE --> API
    REF --> CLI["CLI (python -m bondforge)"]
    FAST --> CLI
```

## Quick Start & Run Commands

### Docker (`make run` / `make build`)
```bash
make build      # Build python:3.12.13-slim image as bondforge:latest
make run        # Build and run sample pricing, invariants, parity, quick benchmark (< 3 min)
```

### Local Development
```bash
python -m venv .venv
pip install -r requirements-dev.txt
```

```bash
make test       # Run full pytest suite (171 tests incl. 100k parity, Hypothesis, QuantLib)
make lint       # Run ruff check across src, tests, bench
make bench      # Run full 1k / 100k / 1M benchmark -> docs/benchmarks.json & docs/benchmarks.md
```

### CLI Examples
```bash
PYTHONPATH=src python -m bondforge price data/sample/term_sheet.json --yield 0.0825 --settlement 2025-04-15
PYTHONPATH=src python -m bondforge yield data/sample/term_sheet.json --clean-price 985.50 --settlement 2025-04-15
PYTHONPATH=src python -m bondforge schedule data/sample/term_sheet.json --settlement 2025-04-15
PYTHONPATH=src python -m bondforge serve --host 127.0.0.1 --port 8000
```
Once `serve` is running, open `http://127.0.0.1:8000/` for the offline single-page UI (term-sheet form, cash-flow table, HTML5 `<canvas>` price-vs-yield chart, risk metrics, and JSON/CSV batch upload).

## API Examples

- `GET /health`
- `POST /price` — street-convention YTM pricing or `ZeroCurve` + `z_spread` discounting
- `POST /yield` — bracketed Newton-bisection YTM solver (`tol=1e-12`)
- `POST /batch` — vectorized NumPy batch pricing
- `POST /schedule` — contractual cash-flow table + optional settlement accrued
- `POST /elasticity` — analytical price-yield elasticity or Huber-robust demand elasticity with bootstrap 95% CI

```bash
curl -s -X POST http://127.0.0.1:8000/price \
  -H "Content-Type: application/json" \
  -d '{
    "term_sheet": {
      "face_value": "1000",
      "coupon_rate": "0.065",
      "frequency": 2,
      "day_count": "ACT/ACT ICMA",
      "issue_date": "2024-01-15",
      "maturity_date": "2029-01-15",
      "business_day_convention": "following",
      "calendar": "INDIA"
    },
    "settlement_date": "2025-04-15",
    "ytm": "0.06"
  }'
```

```bash
curl -s -X POST http://127.0.0.1:8000/batch \
  -H "Content-Type: application/json" \
  -d @data/sample/sample_batch.json
```

```bash
curl -s -X POST http://127.0.0.1:8000/elasticity \
  -H "Content-Type: application/json" \
  -d '{
    "prices": [80, 90, 100, 110, 120],
    "quantities": [150, 120, 100, 84, 72],
    "n_boot": 500,
    "seed": 42
  }'
```

## Repository Layout

- `src/bondforge/models.py` — immutable Pydantic `TermSheet` with cross-field validation
- `src/bondforge/conventions/` — pluggable day counts, business-day rules, sample INDIA holiday calendar (JSON, user-extensible: `data/calendars/india.json`)
- `src/bondforge/schedule/` — backward schedule generator (`PRINCIPAL_QUANTUM = 1e-10`), accrued interest, ex-coupon
- `src/bondforge/reference/` & `src/bondforge/curve/` — `Decimal(34)` street-convention pricer & `ZeroCurve`
- `src/bondforge/fast/` — schedule-cached, chunked vectorized NumPy `float64` engine
- `src/bondforge/solver/` — safeguarded RTSAFE YTM & Z-spread solvers (`ConvergenceError` on failure)
- `src/bondforge/elasticity/` — analytical duration/convexity/DV01/elasticity & Huber log-log demand regression
- `src/bondforge/api/` & `src/bondforge/cli/` — FastAPI app, offline UI, and CLI
- `data/` — sample inputs (`data/sample/sample_batch.json`, `data/sample/sample_batch.csv`, `data/sample/term_sheet.json`, `data/sample_portfolio.json`) & calendars
- `bench/` & `docs/` — benchmark harness, results (`docs/benchmarks.json`), and AI audit log (`docs/ai_audit_notes.md`)
