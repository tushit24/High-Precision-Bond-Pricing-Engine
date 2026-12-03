# AI Audit Notes

Mandatory log of bugs caught in earlier code during development and testing.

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
