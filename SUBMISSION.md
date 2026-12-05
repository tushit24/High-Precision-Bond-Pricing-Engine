# BondForge — Yubi Engineering Campus Challenge (Problem 1)

- **Candidate:** `[YOUR_NAME]`
- **College | Roll:** `[COLLEGE_NAME] | [ROLL_NUMBER]`
- **Repository:** https://github.com/tushit24/High-Precision-Bond-Pricing-Engine
- **Commit:** `<FINAL_FREEZE_COMMIT_HASH>`

---

## 1. Problem Definition

Fixed-income pricing engines must balance two conflicting demands: audit-grade decimal exactness across contractual conventions (stubs, end-of-month rolling, leap years, holiday calendars, ex-coupon periods, step-ups, amortization) and high throughput for portfolio-wide yield-curve repricing. Floating-point shortcuts drift from contractual amounts, while pure decimal loops bottleneck under batch loads.

## 2. Solution Approach

BondForge resolves this via a dual-engine architecture driven strictly by an immutable Pydantic `TermSheet` and pluggable convention registries (no hardcoded lookup tables):

- **Reference Engine (`decimal.Decimal`, `prec=34`, `ROUND_HALF_EVEN`)**: Authoritative truth for cash-flow schedules, street-convention pricing, bracketed root-finding, and analytical risk.
- **Fast Engine (Vectorized NumPy `float64`)**: Consumes identical quantized schedules via per-`TermSheet` LRU caches and 50k-row chunked dense matrices, preserving parity within `1e-9` at high throughput.

**Use Case:** An Indian corporate/G-Sec desk prices an amortizing step-up bond on the RBI holiday calendar, solves YTM from clean quotes, inspects yield-curve sensitivity, and stress-tests 100k–1M scenarios via `POST /batch` or `python -m bondforge`.

## 3. UI Design

An offline single-page dashboard served at `/` (HTML5, CSS, vanilla JS, zero CDN) pairs a validated term-sheet form with live FastAPI calls:
- **Valuation & Risk Cards**: Clean/dirty price, accrued interest, clean % par, YTM, Macaulay/modified duration, convexity, DV01, and price-yield elasticity.
- **Cash-Flow Table**: Accrual bounds, adjusted payment dates, coupon rates, coupon/principal flows, outstanding balance, and stub flags.
- **Price-vs-Yield Canvas & Batch Upload**: `<canvas>` curve over 31 `/batch` yield points around active YTM, plus JSON/CSV batch upload.

## 4. System Architecture and Formulation

1. **Schedule & Conventions**: Registered day-counts (`ACT/360`, `ACT/365F`, `30/360 US`, `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA`), business-day rolls (`Following`, `Modified Following`, `Preceding`, `Unadjusted`), and JSON calendars (`INDIA`). Non-final amortization quantizes to `PRINCIPAL_QUANTUM = Decimal("1e-10")` (`ROUND_HALF_EVEN`), with a final remainder plug `face_value - sum(previous)` guaranteeing exact principal conservation.
2. **Street-Convention Pricing**: $\text{Dirty} = \sum_i \text{CF}_i / (1 + y/f)^{w + i}$, with simple discounting $\text{CF}_0 / (1 + w \cdot y/f)$ in the final partial period; ex-coupon settlements drop the next coupon and apply negative accrued interest.
3. **Solvers & Curves**: Bracketed Newton-bisection (`tol=1e-12`, explicit `ConvergenceError`) for YTM and Z-spread over `ZeroCurve` (`linear_zero`, `log_linear_df`).
4. **Risk & Elasticity**: Analytical duration, convexity, DV01, price-yield elasticity ($-D_{\text{Mod}} \cdot y$), plus Huber-IRLS log-log demand elasticity with seeded 95% bootstrap CI, $R^2$, and constrained revenue maximization.

## 5. Invariants, Concurrency, and Edge Conditions

Every commit runs `ruff` and 165 `pytest` tests verifying: exact principal conservation (`== face_value`), `dirty == clean + accrued`, par = `100`, strict yield monotonicity, pull-to-par, `price -> yield -> price` round-trip (`<= 1e-8`), analytical-vs-bump risk checks, 100k fast-vs-reference parity (`< 1e-9`), `QuantLib` cross-checks (`<= 1e-6`), and byte-identical JSON across `PYTHONHASHSEED` subprocesses and batch shuffles. Adversarial suites cover Feb-29/EOM, 1-day-to-maturity, 50-year monthly bonds, negative/100% yields, holiday settlement, maturity-day/after-maturity handling, and sanitized 4xx/5xx API errors. Frozen `TermSheet` instances and thread-local `localcontext(BONDFORGE_CONTEXT)` ensure thread safety.

## 6. Empirical Benchmarks

From `docs/benchmarks.json` (`seed=20261204`, Python 3.13.13, NumPy 2.3.0, AMD64 12-core):

|Workload|Metric|Result|
|---|---|---|
|Single (`reference_decimal`)|p50/p95/p99|`877.95 / 5351.10 / 5547.26 us`|
|Single (`fast_cached_batch1`)|p50/p95/p99|`68.80 / 117.83 / 149.01 us`|
|Single (`fast_prepared_reprice`)|p50/p95/p99|`38.40 / 46.41 / 67.82 us`|
|Batch `1,000`|Warm E2E / Reprice|`201,649.5 / 743,826.2 bonds/s` (`282.6x / 1042.3x` vs Ref)|
|Batch `100,000`|Warm E2E / Reprice / Mem|`204,759.6 / 701,008.6 bonds/s / 172.99 MB`|
|Batch `1,000,000`|Warm E2E / Reprice / Mem|`204,639.8 / 726,946.5 bonds/s / 221.07 MB`|

## 7. Trade-offs and Scalability

Chunked NumPy vectorization keeps `1M` repricing at `1.375617 s` (`221.07 MB` peak). At **10x scale**, the **exact bottleneck is schedule generation in Python** (cold `1M` E2E takes `10.749541 s` vs `1.375617 s` reprice due to Python date/calendar loops and `Decimal` schedules). **Remediation:** move schedule/day-count kernels to **Numba or Rust**, share the **schedule cache in Redis** across stateless API nodes, and route partitioned batches to **sharded workers**.

## 8. AI Assistance Audit Log

Six bugs surfaced by Hypothesis and parity suites are recorded in `docs/ai_audit_notes.md`:
1. `Remaining -= repayment` used context `prec=28` instead of `prec=34` (`d00226d`).
2. Step-up-only splits missed earlier interior amortization `payment_date` (`d00226d`).
3. Unquantized `1/39` amortization drifted `1e-28` at `face_value=157264`; fixed via `PRINCIPAL_QUANTUM=1e-10` and remainder plug (`4523e4c`).
4. Holiday-rolled payment dates merged adjacent cycles in `_coupon_cycle_slice` (`b61ff02`).
5. Zero-coupon `ACT/ACT ICMA` lacked quasi-period bounds (`b315e12`).
6. Unit-elastic tolerance mismatch (`1e-9` vs `> -1.0`) in `_optimize_revenue` (`9cc2eeb`).

- **Tools Used:** `[CONFIRM_AI_TOOLS_AND_MODELS_USED]`
