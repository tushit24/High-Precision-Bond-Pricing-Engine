**Problem 1 - High-Precision Bond Pricing Engine**

- **Candidate:** `[YOUR_NAME]`
- **College | Roll:** `[COLLEGE_NAME] | [ROLL_NUMBER]`
- **Repository:** https://github.com/tushit24/High-Precision-Bond-Pricing-Engine.git
- **Commit:** `<FINAL_FREEZE_COMMIT_HASH>`

---

## 1. Problem Definition

Fixed-income pricing must reconcile audit-grade `Decimal` exactness across contractual conventions (stubs, end-of-month, holidays, ex-coupon, step-ups, amortization) with high-throughput portfolio repricing. Moreover, the brief's "price elasticity of demand" is ambiguous, so we implement both analytic price-yield elasticity and empirical demand elasticity.

## 2. Solution Approach

BondForge pairs an exact reference engine with a vectorized fast engine behind an immutable Pydantic `TermSheet` and pluggable registries (zero hardcoded lookups):

- **Reference Engine (`decimal.Decimal`, `prec=34`, `ROUND_HALF_EVEN`)**: Authoritative truth for cash-flow schedules, street-convention pricing, bracketed root-finding, and analytical risk.
- **Fast Engine (NumPy `float64`)**: Consumes identical cached schedules in 50k-row chunks for `1e-9` parity at batch scale.

**Use Case:** A desk prices an amortizing step-up bond on the sample `INDIA` holiday calendar (JSON, user-extensible), solves YTM, and stress-tests 1M yield scenarios via `POST /batch` or `python -m bondforge`.

## 3. UI Design

An offline single-page dashboard at `/` (HTML5, CSS, vanilla JS, zero CDN) exposes a validated `TermSheet` form backed by FastAPI. It renders valuation/risk cards, a full cash-flow table, a 31-point HTML5 `<canvas>` price-yield curve via `/batch`, and JSON/CSV batch upload.

## 4. System Architecture and Formulation

1. **Schedule & Conventions**: Pluggable six day-counts, four business-day conventions, and JSON holiday calendars. Backward schedules quantize non-final amortization to `PRINCIPAL_QUANTUM = Decimal("1e-10")` with a remainder plug `face_value - sum(previous)` for exact principal conservation.
2. **Street-Convention Pricing**: $\text{Dirty} = \sum_i \text{CF}_i / (1 + y/f)^{w + i}$, switching to simple discounting $\text{CF}_0 / (1 + w \cdot y/f)$ in the final partial period; ex-coupon drops the next coupon with negative accrued.
3. **Solvers & Curves**: Bracketed Newton-bisection (`tol=1e-12`, explicit `ConvergenceError`) combines Newton speed with guaranteed convergence for YTM and Z-spread over `ZeroCurve` (`linear_zero`, `log_linear_df`).
4. **Risk & Elasticity**: (i) Analytical duration, convexity, DV01, and bump-tested price-yield elasticity ($-D_{\text{Mod}} \cdot y$); (ii) log-log `(price, quantity)` demand regression using Huber-IRLS (robust to outlier orders), seeded 95% bootstrap CI, $R^2$, and revenue optimization.

## 5. Invariants, Concurrency, and Edge Conditions

The suite (167 tests on dev host; 132 passed, 2 module skips for `QuantLib` and `httpx` in the slim container) runs under `ruff` and `pytest`. Invariants verify principal conservation, `dirty == clean + accrued`, par = `100`, yield monotonicity, pull-to-par, `price -> yield -> price` round-trip (`<= 1e-8`), bump-checked risk, `100k` fast parity, and byte-identical JSON across processes and batch shuffles. Adversarial cases test Feb-29/EOM, 1-day maturity, 50y monthly bonds, negative/100% yields, holiday/maturity settlement, and masked API errors. Thread safety uses frozen `TermSheet`, thread-local `BONDFORGE_CONTEXT`, and `tests/invariants/test_concurrency.py` (12-thread `ThreadPoolExecutor` verifying bit-exact `Decimal` output and LRU cache contention).

## 6. Empirical Benchmarks

From `docs/benchmarks.json` (`seed=20261204`, host `Windows-11`, Python `3.13.13`, NumPy `2.3.0`, 12 cores):

|Workload|Metric|Result|
|---|---|---|
|Single (`reference_decimal`)|p50/p95/p99|`877.95 / 5351.10 / 5547.26 us`|
|Single (`fast_cached_batch1`)|p50/p95/p99|`68.80 / 117.83 / 149.01 us`|
|Single (`fast_prepared_reprice`)|p50/p95/p99|`38.40 / 46.41 / 67.82 us`|
|Batch `1,000`|Warm E2E / Reprice|`201,649.5 / 743,826.2 bonds/s` (`282.6x / 1042.3x` vs Ref)|
|Batch `1,000,000`|Warm E2E / Reprice / Mem|`204,639.8 / 726,946.5 bonds/s / 221.07 MB`|

## 7. Trade-offs and Scalability

Vectorized chunked discounting keeps `1M` repricing at `1.375617 s`. At **10x scale**, the **exact bottleneck is schedule generation in Python** (cold `1M` E2E takes `10.749541 s` vs `1.375617 s` reprice). **Remediation:** move schedule/day-count kernels to **Numba or Rust**, share the **schedule cache in Redis**, and dispatch chunks across **sharded workers**.

## 8. AI Assistance Audit Log

Six bugs surfaced by Hypothesis and parity suites are recorded in `docs/ai_audit_notes.md`:
1. `Remaining -= repayment` used context `prec=28` instead of `prec=34` (`d00226d`).
2. Step-up-only splits missed earlier interior amortization `payment_date` (`d00226d`).
3. Unquantized `1/39` amortization drifted `1e-28` at `face_value=157264`; fixed via `PRINCIPAL_QUANTUM=1e-10` and remainder plug (`4523e4c`).
4. Holiday-rolled payment dates merged adjacent cycles in `_coupon_cycle_slice` (`b61ff02`).
5. Zero-coupon `ACT/ACT ICMA` lacked quasi-period bounds (`b315e12`).
6. Unit-elastic tolerance mismatch (`1e-9` vs `> -1.0`) in `_optimize_revenue` (`9cc2eeb`).

- **Tools Used:** `[CONFIRM_AI_TOOLS_AND_MODELS_USED]`
