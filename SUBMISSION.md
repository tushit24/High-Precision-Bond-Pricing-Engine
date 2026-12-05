**Problem 1 - High-Precision Bond Pricing Engine**

- **Candidate:** Tushit Tiwari
- **College | Roll:** Vellore Institute of Technology | 23BEY10049
- **Repository:** https://github.com/tushit24/High-Precision-Bond-Pricing-Engine.git
- **Commit**:b6556c8dd87b2ee35ea1aeaf2a8c136b710ca658

---

## 1. Problem Definition

Fixed-income engines must reconcile audit-grade `Decimal` exactness across contractual conventions (stubs, EOM, holidays, ex-coupon, step-ups, amortization) with portfolio-scale batch throughput. The brief's "price elasticity of demand" is also ambiguous, so we implement both `(i) analytic price-yield elasticity = -ModDuration * y` (bump-tested) and `(ii) empirical demand elasticity from (price, quantity) observations via log-log regression`.

## 2. Solution Approach

BondForge pairs an exact engine with a vectorized engine behind an immutable Pydantic `TermSheet` and pluggable registries (no hardcoded lookups):
- **Reference (`Decimal`, `prec=34`, `ROUND_HALF_EVEN`)**: Contractual schedules, street pricing, root-finding, and risk.
- **Fast (NumPy `float64`)**: Cached schedules in 50k chunks for batch pricing.

**Use Case:** Price an amortizing step-up bond on the sample `INDIA` holiday calendar (JSON, user-extensible), solve YTM, and stress-test 1M scenarios via `/batch` or `python -m bondforge`.

## 3. UI Design

An offline dashboard at `/` (HTML5, CSS, vanilla JS, zero CDN) pairs a `TermSheet` form with FastAPI endpoints. It shows valuation/risk cards, full cash flows, a 31-point `<canvas>` price-yield curve, and JSON/CSV batch upload.

## 4. System Architecture and Formulation

1. **Schedule & Conventions**: Six day-counts, four business-day conventions, JSON holiday calendars. Non-final amortization quantizes to `PRINCIPAL_QUANTUM = Decimal("1e-10")` with plug `face_value - sum(previous)` for exact principal conservation.
2. **Street Pricing**: $\text{Dirty}=\sum_i \text{CF}_i/(1+y/f)^{w+i}$, using $\text{CF}_0/(1+w\cdot y/f)$ in final partial periods; ex-coupon drops next coupon with negative accrued.
3. **Solvers & Curves**: Bracketed Newton-bisection (`tol=1e-12`, explicit `ConvergenceError`) gives Newton speed with guaranteed convergence for YTM and `ZeroCurve` (`linear_zero`, `log_linear_df`) Z-spread.
4. **Elasticity**: Analytical duration/convexity/DV01/price-yield elasticity, plus Huber-IRLS log-log regression (robust to outlier orders), seeded 95% bootstrap CI, $R^2$, and revenue optimization.

## 5. Invariants, Concurrency, and Edge Conditions

The suite (`167` passed on dev host; `132` passed, `2` module skips for `QuantLib` and `httpx` in slim container) runs under `ruff` and `pytest`. Tests verify principal conservation, `dirty == clean + accrued`, par=100, monotonicity, pull-to-par, round-trip `<= 1e-8`, bump-checked risk, 100k parity, deterministic JSON, adversarial date/yield edges, and masked API errors. Frozen `TermSheet`, thread-local `BONDFORGE_CONTEXT`, and `tests/invariants/test_concurrency.py` (12-thread `ThreadPoolExecutor` bit-exact vs single-threaded `Decimal` under LRU contention) verify thread safety.

## 6. Empirical Benchmarks

From `docs/benchmarks.json`:

|Workload|Metric|Result|
|---|---|---|
|Single (`reference_decimal`)|p50/p95/p99|`877.95/5351.10/5547.26 us`|
|Single (`fast_cached_batch1`)|p50/p95/p99|`68.80/117.83/149.01 us`|
|Single (`fast_prepared_reprice`)|p50/p95/p99|`38.40/46.41/67.82 us`|
|Batch `1,000`|Warm E2E/Reprice|`201,649.5/743,826.2 bonds/s` (`282.6x/1042.3x` vs Ref)|
|Batch `1,000,000`|Warm E2E/Reprice/Mem|`204,639.8/726,946.5 bonds/s`, `221.07 MB`|

**Environment & Parity:** Measured on host (`Windows-11-10.0.26300-SP0`, `AMD64` 12-core, 1 thread, Python `3.13.13`, NumPy `2.3.0`, `seed=20261204`) over 100 templates (64 for 1,000 single samples): `face=1000`, `4%–9%` coupon, freq `{1,2,4,12}`, 5 day-counts (excl. ISDA), `2–9y`, `unadjusted`/`weekend`, yields `1%–12%` (single) / `2%–9.99%` (batch). `Cold` clears caches; `Warm` reuses schedules; `Ref` runs sequential `Decimal` on those 1,000 bonds. Over 100k random bonds (`docs/parity_results.json`), max `|fast-ref|` per 100 face is `2.22e-12` (`p99.9`: `8.24e-13` clean, `8.53e-13` dirty); over 42 unadjusted `QuantLib` 1.44 cases (`30/360 US`, `30E/360`, `ACT/ACT ICMA`, zero `ACT/365F`; rolled BDCs excluded since QuantLib shifts discount dates), max `|QuantLib-ref|` is `4.26e-13` per 100 face.

## 7. Trade-offs and Scalability

At **10M bonds (10x)**, cold E2E extrapolates to `~107.50s` (`10 * 10.749541s` at 1M) while peak memory should remain flat (`~221 MB`) via 50k chunking (extrapolated, unverified at 10M). **Exact bottleneck:** Python schedule generation (`10.749541s` cold vs `1.375617s` reprice at 1M); **remediation:** **Numba/Rust** kernels, **Redis schedule cache**, **sharded workers**. Trade-offs: (1) `float64` parity vs throughput (`2.22e-12` max/100 error for `282.6x` warm / `1042.3x` reprice speedup); (2) cache RAM vs cold-start (`221.07 MB` cuts 1M E2E `10.749541s -> 4.886634s`); (3) `1e-10` quantization (`<= 5e-11` installment deviation for exact conservation).

## 8. AI Assistance Audit Log

Six Hypothesis/parity defects are logged in `docs/ai_audit_notes.md`:
1. `Remaining -= repayment` used `prec=28` vs `prec=34` (`d00226d`).
2. Step-up-only splits missed earlier interior amortization `payment_date` (`d00226d`).
3. Unquantized `1/39` amortization drifted `1e-28` at `face_value=157264`; fixed via `PRINCIPAL_QUANTUM=1e-10` and plug (`4523e4c`).
5. Zero-coupon `ACT/ACT ICMA` lacked quasi-period bounds (`b315e12`).
6. Unit-elastic tolerance mismatch (`1e-9` vs `> -1.0`) in `_optimize_revenue` (`9cc2eeb`).

Bug 3 stemmed from conflicting spec rules (exact principal conservation vs output-only rounding), surfaced by Hypothesis.

**Bug 4 Diagnosis (`b61ff02`):** Hypothesis `test_accrued_interest_sign_and_boundary_properties` returned `0.000583...` instead of `0` on `2021-03-13` (Saturday `first_coupon_date`) before a `2021-03-14` amortization (`following`/`weekend`). Both rolled to `2021-03-15`, so `_coupon_cycle_slice` (`accrued.py`) and `_group_coupon_cycles` (`reference/pricer.py`) merged across the coupon boundary on matching `payment_date` and zero principal. Adding `accrual_end < ref_end` (`_same_coupon_cycle`) in `b61ff02` fixed it.

- **Tools Used:** Antigravity (model: Gemini 4 Hydrogen) for code generation; Claude (claude.ai) for problem selection and prompt design.
