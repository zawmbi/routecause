"""The four metric definitions."""

from routecause.metrics import a14, completion_factor, d0, first_flight_d0
from tests.helpers import make_leg, run_pipeline


def build_example():
    return run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", dep_delay=0, arr_delay=14),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1200", dep_delay=1, arr_delay=15),
            make_leg("N2", "ORD", "SFO", "2026-03-10", "0700", dep_delay=-3, arr_delay=-10),
            make_leg("N2", "SFO", "ORD", "2026-03-10", "1400", cancelled=True),
        ]
    )


def test_d0_counts_departures_at_or_before_schedule():
    result = d0(build_example())
    # Three flights departed. Delays 0 and -3 are on time, +1 is not.
    assert result["denominator"] == 3
    assert result["numerator"] == 2


def test_a14_counts_arrivals_within_14_minutes():
    result = a14(build_example())
    # 14 and -10 are within 14 minutes. 15 is not.
    assert result["denominator"] == 3
    assert result["numerator"] == 2


def test_completion_factor_is_operated_over_scheduled():
    result = completion_factor(build_example())
    assert result["numerator"] == 3
    assert result["denominator"] == 4


def test_first_flight_d0_uses_only_first_departures():
    result = first_flight_d0(build_example())
    # N1's 08:00 (on time) and N2's 07:00 (early).
    assert result["denominator"] == 2
    assert result["numerator"] == 2
