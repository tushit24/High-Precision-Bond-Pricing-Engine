# AI Audit Notes

Mandatory log of real bugs caught by property-based (Hypothesis), parity, and unit tests during development and testing.

- **Tools Used:** Antigravity (model: Gemini 4 Hydrogen) for code generation; Claude (claude.ai) for problem selection and prompt design.
- **Total Logged Fixes:** 6

| Date | Phase | Defect | Fix Commit | Guarding Test(s) |
| --- | --- | --- | --- | --- |
| 2026-12-04 | Phase 2 | Schedule precision drift on amortization subtraction (`prec=28` vs `prec=34`) | `d00226d` | `test_schedule_continuity_and_principal_conservation` |
| 2026-12-04 | Phase 2 | Non-monotonic `payment_date` on step-up before amortization split | `d00226d` | `test_schedule_continuity_and_principal_conservation` |
| 2026-12-04 | Phase 3 | Amortization principal grid conflict at 34-digit precision (`1/39`) | `4523e4c` | `test_schedule_continuity_and_principal_conservation`, `test_amortization_quantization_error_bounds` |
| 2026-12-04 | Phase 3 | Holiday-rolled payment dates merging adjacent coupon cycles | `b61ff02` | `test_accrued_interest_sign_and_boundary_properties` |
| 2026-12-04 | Phase 4 | `ACT/ACT ICMA` failure on zero-coupon bonds (`frequency=0`) | `b315e12` | `test_fast_vs_reference_parity_100k_bonds`, `test_fast_vs_reference_end_to_end_distinct_bonds` |
| 2026-12-04 | Phase 4 | Unit-elastic threshold mismatch in `_optimize_revenue` | `9cc2eeb` | `test_unit_elastic_and_custom_price_bounds_and_determinism` |

---

## 2026-12-04 — Phase 2: Schedule Precision Drift on Amortization Subtraction

- **Symptom**: `test_schedule_continuity_and_principal_conservation` failed under Hypothesis (`face_value=101`, `amortization_schedule` with `1/3` and `2/3` fractions) with `sum(p.principal_repayment for p in sched) == Decimal('101.0000000000000000000000000033') != Decimal('101')`.
- **Root Cause**: `_repayment_for_end` in `src/bondforge/schedule/generator.py` multiplied `face_value * fraction` inside `localcontext(BONDFORGE_CONTEXT)` (`prec=34`), but `generate_schedule` executed `remaining -= repayment` outside that context (using Python's default `prec=28`), rounding `remaining` to 28 digits before the final close-out repayment.
- **Fix**: Wrapped `remaining -= repayment` inside `with localcontext(BONDFORGE_CONTEXT):` in `generate_schedule` (`src/bondforge/schedule/generator.py`, commit `d00226d`).
- **Guarding Test**: `test_schedule_continuity_and_principal_conservation` in `tests/schedule/test_schedule_properties.py`.

---

## 2026-12-04 — Phase 2: Non-Monotonic `payment_date` on Step-Up Before Amortization Split

- **Symptom**: `test_schedule_continuity_and_principal_conservation` failed under Hypothesis when an interior `step_up_schedule` date (`2020-01-02`) preceded an interior `amortization_schedule` date (`2020-01-03`) inside a single coupon period ending `2020-01-31`: `period[0].payment_date` (`2020-01-31`) exceeded `period[1].payment_date` (`2020-01-03`).
- **Root Cause**: `_split_bounds_on_events` in `src/bondforge/schedule/generator.py` assigned `pay_anchor = a_end` (the enclosing coupon date) to any sub-period ending on a step-up-only date, ignoring earlier interior amortization payment dates between `pt` and `a_end`.
- **Fix**: Updated `_split_bounds_on_events` to set `pay_anchor` for step-up-only split points to the earliest interior amortization date `d >= pt` if one exists, falling back to `a_end` (`src/bondforge/schedule/generator.py`, commit `d00226d`).
- **Guarding Test**: `test_schedule_continuity_and_principal_conservation` in `tests/schedule/test_schedule_properties.py`.

---

## 2026-12-04 — Phase 3: Amortization Principal Grid Conflict at 34-Digit Precision

- **Symptom**: `test_schedule_continuity_and_principal_conservation` failed under Hypothesis (`face_value=157264`, fractions `1/39`, `1/39`, `37/39`) with `sum(p.principal_repayment for p in sched) == Decimal('157263.9999999999999999999999999999')` (`1e-28` off `Decimal('157264')`, 1 ULP at 34 digits).
- **Root Cause**: The invariant "principal sums exactly to face" was specified alongside "round only at output boundaries". Hypothesis exposed that the two are incompatible at 34-digit floating-point precision when repeating fractions (`1/39`) leave unquantized digits beyond `face_value`'s 34-digit ULP (`p0 + p1` retains an extra fractional digit relative to `157264`, so `(F - p0) - p1` and `F - (p0 + p1)` differ by 1 ULP).
- **Fix**: Introduced `PRINCIPAL_QUANTUM = Decimal("1e-10")` in `src/bondforge/schedule/generator.py`, quantized each non-final amortization repayment via `ROUND_HALF_EVEN`, computed the final repayment as the remainder plug `face_value - sum(previous)`, and constrained `TermSheet.face_value` to at most 22 integer digits in `src/bondforge/models.py` (`4523e4c`).
- **Guarding Test**: `test_schedule_continuity_and_principal_conservation` (`@example` regression) and `test_amortization_quantization_error_bounds` in `tests/schedule/test_schedule_properties.py`.

---

## 2026-12-04 — Phase 3: Holiday-Rolled Payment Dates Merging Adjacent Coupon Cycles

- **Symptom**: `test_accrued_interest_sign_and_boundary_properties` failed under Hypothesis when `first_coupon_date=2021-03-13` (Saturday) was immediately followed by an interior amortization date `2021-03-14` (Sunday) under `business_day_convention="following"` (`calendar="weekend"`): `accrued_interest` on `2021-03-13` returned `0.000583...` instead of `0`.
- **Root Cause**: `_coupon_cycle_slice` in `src/bondforge/schedule/accrued.py` (and `_group_coupon_cycles` in `src/bondforge/reference/pricer.py`) grouped adjacent periods solely by `payment_date == next.payment_date` and `principal_repayment == 0`. When both `2021-03-13` and `2021-03-14` rolled to Monday `2021-03-15`, the prior coupon period merged into the subsequent period across the `2021-03-13` coupon boundary.
- **Fix**: Restricted cycle merging in `_coupon_cycle_slice` and `_group_coupon_cycles` to interior split sub-periods (`prev.accrual_end < prev.ref_end`) so grouping never crosses a true coupon boundary (`b61ff02`).
- **Guarding Test**: `test_accrued_interest_sign_and_boundary_properties` (`@example` regression) in `tests/schedule/test_schedule_properties.py`.

---

## 2026-12-04 — Phase 4: `ACT/ACT ICMA` Failure on Zero-Coupon Bonds (`frequency=0`)

- **Symptom**: `test_fast_vs_reference_parity_100k_bonds` and `test_fast_vs_reference_end_to_end_distinct_bonds` raised `ValueError: ACT/ACT ICMA requires frequency in {1, 2, 4, 12}` whenever a randomly generated zero-coupon bond (`frequency=0`) selected `day_count="ACT/ACT ICMA"`.
- **Root Cause**: `build_remaining_flows` in `src/bondforge/reference/pricer.py` called `day_count_fraction` without `ref_start`, `ref_end`, or `frequency` for `frequency == 0`, while `_cycle_coupon_amount` and `get_cached_schedule_data` (`src/bondforge/fast/cache.py`) also invoked `day_count_fraction(..., frequency=0)` unnecessarily when `coupon_rate == 0`.
- **Fix**: Added `zero_coupon_year_fraction` in `src/bondforge/reference/pricer.py` using quasi-coupon reference periods at `eff_freq`, skipped `day_count_fraction` in `_cycle_coupon_amount` when `coupon_rate == 0`, and aligned `src/bondforge/fast/cache.py` (`b315e12`).
- **Guarding Test**: `test_fast_vs_reference_parity_100k_bonds` and `test_fast_vs_reference_end_to_end_distinct_bonds` in `tests/fast/test_parity_100k.py`.

---

## 2026-12-04 — Phase 4: Unit-Elastic Threshold Mismatch in Revenue Optimizer

- **Symptom**: `test_unit_elastic_and_custom_price_bounds_and_determinism` failed with `revenue_maximizing_price == 160.0` instead of `120.0` (geometric mean) when `beta = -0.9999999999999986` was classified as `"unit_elastic"`.
- **Root Cause**: `_classify_elasticity` in `src/bondforge/elasticity/demand.py` used a `1e-9` tolerance around `|beta| == 1.0`, whereas `_optimize_revenue` tested `beta > -1.0` with exact float inequality, causing 1-ULP floating-point noise above `-1.0` to take the inelastic branch (`high_p`).
- **Fix**: Aligned `_optimize_revenue` in `src/bondforge/elasticity/demand.py` to treat `abs(beta + 1.0) <= 1e-9` as unit elastic (`9cc2eeb`).
- **Guarding Test**: `test_unit_elastic_and_custom_price_bounds_and_determinism` in `tests/elasticity/test_demand_elasticity.py`.


