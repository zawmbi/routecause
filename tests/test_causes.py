"""Traps 4, 5 and 9: the airline-reported cause fields."""

import pandas as pd

from routecause.causes import (
    CAUSE_COLUMNS,
    CAUSE_LABELS,
    CAUSE_NOT_REPORTED,
    CAUSE_REPORTED,
    share_of_causes_matching_arrival_delay,
    total_cause_minutes,
)
from tests.helpers import make_leg, run_pipeline

FULL_CAUSES = {
    "CarrierDelay": 20,
    "WeatherDelay": 0,
    "NASDelay": 5,
    "SecurityDelay": 0,
    "LateAircraftDelay": 15,
}


def test_small_delay_has_cause_not_reported_and_never_zero():
    # Trap 4: an arrival 10 minutes late has no cause fields in BTS.
    legs = run_pipeline(
        [make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", dep_delay=10, arr_delay=10)]
    )
    assert legs.loc[0, "cause_status"] == CAUSE_NOT_REPORTED
    for column_name in CAUSE_COLUMNS:
        assert pd.isna(legs.loc[0, column_name])


def test_zeros_on_a_small_delay_are_blanked_out():
    # Trap 4: if a file ever carried zeros below the threshold, they must
    # not survive as "zero minutes of carrier delay".
    zero_causes = dict.fromkeys(CAUSE_COLUMNS, 0)
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0800", arr_delay=5, causes=zero_causes
            )
        ]
    )
    assert legs.loc[0, "cause_status"] == CAUSE_NOT_REPORTED
    for column_name in CAUSE_COLUMNS:
        assert pd.isna(legs.loc[0, column_name])


def test_delay_of_15_or_more_with_causes_is_reported():
    legs = run_pipeline(
        [
            make_leg(
                "N1",
                "ORD",
                "DEN",
                "2026-03-10",
                "0800",
                dep_delay=50,
                arr_delay=40,
                causes=FULL_CAUSES,
            )
        ]
    )
    assert legs.loc[0, "cause_status"] == CAUSE_REPORTED
    assert legs.loc[0, "CarrierDelay"] == 20
    # A zero inside a reported set is a real zero and is kept.
    assert legs.loc[0, "WeatherDelay"] == 0


def test_causes_add_up_to_arrival_delay_not_departure_delay():
    # Trap 5: departure delay is 50, arrival delay is 40. The five
    # fields sum to 40.
    legs = run_pipeline(
        [
            make_leg(
                "N1",
                "ORD",
                "DEN",
                "2026-03-10",
                "0800",
                dep_delay=50,
                arr_delay=40,
                causes=FULL_CAUSES,
            )
        ]
    )
    total = total_cause_minutes(legs).loc[0]
    assert total == legs.loc[0, "ArrDelay"]
    assert total != legs.loc[0, "DepDelay"]
    assert share_of_causes_matching_arrival_delay(legs)["share"] == 1.0


def test_cause_total_is_empty_when_not_reported():
    legs = run_pipeline([make_leg("N1", "ORD", "DEN", "2026-03-10", "0800")])
    assert pd.isna(total_cause_minutes(legs).loc[0])


def test_weather_field_is_never_labelled_as_all_weather():
    # Trap 9: most ordinary bad weather is coded under NASDelay.
    assert "Extreme weather" in CAUSE_LABELS["WeatherDelay"]
    assert "includes non-extreme weather" in CAUSE_LABELS["NASDelay"]
    for label in CAUSE_LABELS.values():
        assert "airline-reported category" in label
