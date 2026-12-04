"""Hypothesis property-based tests for schedules, principal conservation, and accrued."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext

from hypothesis import example, given, settings
from hypothesis import strategies as st

from bondforge import TermSheet
from bondforge.conventions import day_count_fraction, get_calendar
from bondforge.decimal_ctx import BONDFORGE_CONTEXT
from bondforge.schedule import PRINCIPAL_QUANTUM, accrued_interest, generate_schedule

_DAY_COUNTS = ("ACT/360", "ACT/365F", "30/360 US", "30E/360", "ACT/ACT ISDA", "ACT/ACT ICMA")
_BDCS = ("unadjusted", "following", "modified_following", "preceding")
_CALENDARS = ("weekend", "INDIA", "none")


@st.composite
def term_sheets(draw: st.DrawFn, *, allow_zero: bool = True) -> TermSheet:
    """Generate arbitrary valid TermSheet instances including stubs, amort, and step-up."""
    freq_choices = [0, 1, 2, 4, 12] if allow_zero else [1, 2, 4, 12]
    freq = draw(st.sampled_from(freq_choices))
    issue = draw(st.dates(min_value=date(2020, 1, 1), max_value=date(2028, 12, 31)))
    tenor_days = draw(st.integers(min_value=30, max_value=3650))
    maturity = issue + timedelta(days=tenor_days)
    face = Decimal(draw(st.integers(min_value=100, max_value=1_000_000)))
    bps = draw(st.integers(min_value=0, max_value=1500))
    coupon = Decimal("0") if freq == 0 else Decimal(bps) / Decimal("10000")

    first_coupon: date | None = None
    if freq != 0 and tenor_days > 60 and draw(st.booleans()):
        offset = draw(st.integers(min_value=15, max_value=tenor_days - 1))
        first_coupon = issue + timedelta(days=offset)

    amort_schedule: list[tuple[date, Decimal]] | None = None
    if tenor_days >= 10 and draw(st.booleans()):
        n_steps = draw(st.integers(min_value=2, max_value=4))
        if tenor_days >= n_steps + 1:
            offsets = sorted(
                draw(
                    st.lists(
                        st.integers(min_value=1, max_value=tenor_days - 1),
                        min_size=n_steps - 1,
                        max_size=n_steps - 1,
                        unique=True,
                    )
                )
            )
            dates = [issue + timedelta(days=o) for o in offsets] + [maturity]
            weights = draw(
                st.lists(
                    st.integers(min_value=1, max_value=100),
                    min_size=n_steps,
                    max_size=n_steps,
                )
            )
            total_w = Decimal(sum(weights))
            fracs = [Decimal(w) / total_w for w in weights[:-1]]
            fracs.append(Decimal("1") - sum(fracs))
            if all(Decimal("0") < f <= Decimal("1") for f in fracs):
                amort_schedule = list(zip(dates, fracs, strict=True))

    step_up_schedule: list[tuple[date, Decimal]] | None = None
    if freq != 0 and tenor_days >= 10 and draw(st.booleans()):
        n_steps = draw(st.integers(min_value=1, max_value=3))
        if tenor_days - 1 >= n_steps:
            offsets = sorted(
                draw(
                    st.lists(
                        st.integers(min_value=1, max_value=tenor_days - 1),
                        min_size=n_steps,
                        max_size=n_steps,
                        unique=True,
                    )
                )
            )
            rates = [
                Decimal(draw(st.integers(min_value=0, max_value=1500))) / Decimal("10000")
                for _ in offsets
            ]
            step_up_schedule = [
                (issue + timedelta(days=o), r) for o, r in zip(offsets, rates, strict=True)
            ]

    ex_days = 0
    if freq != 0 and tenor_days > 15 and draw(st.booleans()):
        ex_days = draw(st.integers(min_value=1, max_value=min(14, tenor_days - 1)))

    return TermSheet(
        face_value=face,
        coupon_rate=coupon,
        frequency=freq,  # type: ignore[arg-type]
        day_count=draw(st.sampled_from(_DAY_COUNTS)),
        issue_date=issue,
        first_coupon_date=first_coupon,
        maturity_date=maturity,
        business_day_convention=draw(st.sampled_from(_BDCS)),
        calendar=draw(st.sampled_from(_CALENDARS)),
        eom=draw(st.booleans()),
        amortization_schedule=amort_schedule,
        step_up_schedule=step_up_schedule,
        ex_coupon_days=ex_days,
        settlement_lag_days=draw(st.integers(min_value=0, max_value=5)),
    )


@settings(max_examples=120)
@example(
    ts=TermSheet(
        face_value=Decimal("157264"),
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count="ACT/360",
        issue_date=date(2020, 1, 1),
        maturity_date=date(2020, 1, 31),
        business_day_convention="unadjusted",
        calendar="weekend",
        eom=False,
        amortization_schedule=[
            (date(2020, 1, 2), Decimal("1") / Decimal("39")),
            (date(2020, 1, 3), Decimal("1") / Decimal("39")),
            (date(2020, 1, 31), Decimal("1") - Decimal("2") * (Decimal("1") / Decimal("39"))),
        ],
    )
)
@given(ts=term_sheets())
def test_schedule_continuity_and_principal_conservation(ts: TermSheet) -> None:
    """Dates are strictly increasing & contiguous; principal sums exactly to face_value."""
    sched = generate_schedule(ts)
    assert len(sched) >= 1
    assert sched[0].accrual_start == ts.issue_date
    assert sched[-1].accrual_end == ts.maturity_date

    cal = get_calendar(ts.calendar)
    with localcontext(BONDFORGE_CONTEXT):
        for i, period in enumerate(sched):
            assert period.accrual_start < period.accrual_end
            assert period.principal_repayment >= Decimal("0")
            assert period.outstanding_principal >= Decimal("0")
            assert period.outstanding_principal >= period.principal_repayment
            if ts.business_day_convention != "unadjusted":
                assert cal.is_business_day(period.payment_date)
            if i + 1 < len(sched):
                nxt = sched[i + 1]
                assert period.accrual_end == nxt.accrual_start
                assert period.payment_date <= nxt.payment_date
                assert period.outstanding_principal - period.principal_repayment == (
                    nxt.outstanding_principal
                )

        assert sum(p.principal_repayment for p in sched) == ts.face_value
        assert sched[-1].outstanding_principal - sched[-1].principal_repayment == Decimal("0")


@settings(max_examples=120)
@given(ts=term_sheets())
def test_amortization_quantization_error_bounds(ts: TermSheet) -> None:
    """Non-final repayments stay within Q/2 of exact; final plug stays within n*Q/2."""
    if ts.amortization_schedule is None:
        return
    sched = generate_schedule(ts)
    repay_by_date = {p.accrual_end: p.principal_repayment for p in sched}
    n = len(ts.amortization_schedule)
    half_q = PRINCIPAL_QUANTUM / Decimal("2")
    with localcontext(BONDFORGE_CONTEXT):
        for idx, (amort_date, frac) in enumerate(ts.amortization_schedule):
            actual = repay_by_date.get(amort_date, Decimal("0"))
            target = ts.face_value * frac
            bound = n * half_q if idx == n - 1 else half_q
            assert abs(actual - target) <= bound


@settings(max_examples=80)
@example(
    ts=TermSheet(
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0001"),
        frequency=1,
        day_count="ACT/360",
        issue_date=date(2021, 2, 20),
        first_coupon_date=date(2021, 3, 13),
        maturity_date=date(2021, 4, 22),
        business_day_convention="following",
        calendar="weekend",
        eom=False,
        amortization_schedule=[
            (date(2021, 3, 14), Decimal("0.5")),
            (date(2021, 4, 22), Decimal("0.5")),
        ],
    ),
    settle_frac=0.5,
)
@given(ts=term_sheets(allow_zero=False), settle_frac=st.floats(min_value=0.01, max_value=0.99))
def test_accrued_interest_sign_and_boundary_properties(
    ts: TermSheet,
    settle_frac: float,
) -> None:
    """Accrued interest is 0 on coupon-cycle ends and matches cum/ex-coupon sign."""
    sched = generate_schedule(ts)
    assert accrued_interest(ts, ts.issue_date, schedule=sched) == Decimal("0")
    assert accrued_interest(ts, ts.maturity_date, schedule=sched) == Decimal("0")
    for i, period in enumerate(sched):
        is_coupon_end = period.accrual_end == period.ref_end
        if is_coupon_end and i + 1 < len(sched):
            nxt_end = sched[i + 1].accrual_end
            in_next_ex = (
                ts.ex_coupon_days > 0
                and (nxt_end - period.accrual_end).days <= ts.ex_coupon_days
            )
            if not in_next_ex:
                assert accrued_interest(ts, period.accrual_end, schedule=sched) == Decimal("0")

    life = (ts.maturity_date - ts.issue_date).days
    offset = max(1, min(life - 1, int(life * settle_frac)))
    settle = ts.issue_date + timedelta(days=offset)
    ai = accrued_interest(ts, settle, schedule=sched)
    if ts.ex_coupon_days == 0:
        assert ai >= Decimal("0")


@settings(max_examples=100)
@given(
    conv=st.sampled_from(["ACT/360", "ACT/365F", "30/360 US", "30E/360", "ACT/ACT ISDA"]),
    d1=st.dates(min_value=date(2000, 1, 1), max_value=date(2035, 12, 31)),
    span1=st.integers(min_value=0, max_value=1000),
    span2=st.integers(min_value=0, max_value=1000),
)
def test_day_count_monotonicity_and_non_negativity(
    conv: str,
    d1: date,
    span1: int,
    span2: int,
) -> None:
    """Day-count fractions are non-negative and monotonically non-decreasing in end date."""
    d2 = d1 + timedelta(days=span1)
    d3 = d2 + timedelta(days=span2)
    f12 = day_count_fraction(conv, d1, d2)
    f13 = day_count_fraction(conv, d1, d3)
    assert f12 >= Decimal("0")
    assert f13 >= f12
