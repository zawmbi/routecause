"""Traps 1 and 2: local hhmm times, time zones, 2400 and midnight."""

import pandas as pd

from routecause.timestamps import hhmm_to_minutes
from tests.helpers import make_leg, run_pipeline, utc


def test_hhmm_text_becomes_minutes_after_midnight():
    minutes = hhmm_to_minutes(pd.Series(["0005", "0930", "2359"], dtype="string"))
    assert list(minutes) == [5, 570, 1439]


def test_2400_is_midnight_at_the_end_of_the_day():
    # Trap 1: 2400 must not be rejected or read as 00:00 of the same day.
    legs = run_pipeline([make_leg("N1", "ORD", "DEN", "2026-03-20", "2400")])
    # 24:00 on March 20 in Chicago (UTC-5 in daylight time) is 05:00 UTC
    # on March 21.
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-21 05:00")


def test_local_time_is_converted_with_the_origin_airport_zone():
    # Trap 1: the same clock time is a different instant in each zone.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-20", "0900"),
            make_leg("N2", "SFO", "DEN", "2026-03-20", "0900"),
        ]
    )
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-20 14:00")
    assert legs.loc[1, "sched_dep_utc"] == utc("2026-03-20 16:00")


def test_arrival_is_in_utc_even_when_the_destination_zone_differs():
    # ORD 09:00 CDT plus 150 minutes is 16:30 UTC, whatever Denver's
    # clock shows.
    legs = run_pipeline(
        [make_leg("N1", "ORD", "DEN", "2026-03-20", "0900", elapsed=150)]
    )
    assert legs.loc[0, "sched_arr_utc"] == utc("2026-03-20 16:30")


def test_conversion_is_date_aware_across_the_daylight_saving_change():
    # Daylight saving time began on March 8, 2026. Chicago is UTC-6 the
    # day before and UTC-5 on the day itself after 2 a.m.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-07", "0800"),
            make_leg("N2", "ORD", "DEN", "2026-03-08", "0800"),
        ]
    )
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-07 14:00")
    assert legs.loc[1, "sched_dep_utc"] == utc("2026-03-08 13:00")


def test_flight_before_the_change_on_daylight_saving_day_uses_standard_time():
    # 01:30 on March 8 is still standard time (UTC-6).
    legs = run_pipeline([make_leg("N1", "ORD", "DEN", "2026-03-08", "0130")])
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-08 07:30")


def test_flight_in_the_air_during_the_change_has_the_right_duration():
    # Departs 01:30 standard time, flies 120 minutes. The local clock
    # jumps an hour mid-flight, but the UTC arrival is exactly 120
    # minutes after the UTC departure.
    legs = run_pipeline(
        [make_leg("N1", "ORD", "EWR", "2026-03-08", "0130", elapsed=120)]
    )
    duration = legs.loc[0, "sched_arr_utc"] - legs.loc[0, "sched_dep_utc"]
    assert duration == pd.Timedelta(minutes=120)
    assert legs.loc[0, "sched_arr_utc"] == utc("2026-03-08 09:30")


def test_airport_without_daylight_saving_keeps_its_offset():
    # Phoenix stays on UTC-7 all year.
    legs = run_pipeline(
        [
            make_leg("N1", "PHX", "DEN", "2026-03-07", "0800"),
            make_leg("N2", "PHX", "DEN", "2026-03-08", "0800"),
        ]
    )
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-07 15:00")
    assert legs.loc[1, "sched_dep_utc"] == utc("2026-03-08 15:00")


def test_delayed_departure_that_crosses_midnight_lands_on_the_next_day():
    # Trap 2: scheduled 23:30 on March 10, left 45 minutes late. The
    # actual departure is 00:15 on March 11 local, which is 05:15 UTC.
    legs = run_pipeline(
        [make_leg("N1", "ORD", "DEN", "2026-03-10", "2330", dep_delay=45, arr_delay=45)]
    )
    assert legs.loc[0, "sched_dep_utc"] == utc("2026-03-11 04:30")
    assert legs.loc[0, "actual_dep_utc"] == utc("2026-03-11 05:15")


def test_arrival_after_midnight_is_on_the_next_day():
    # Trap 2: scheduled 22:00, 180 minutes long, arrives 30 minutes late.
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "EWR", "2026-03-10", "2200", elapsed=180, arr_delay=30
            )
        ]
    )
    assert legs.loc[0, "sched_arr_utc"] == utc("2026-03-11 06:00")
    assert legs.loc[0, "actual_arr_utc"] == utc("2026-03-11 06:30")


def test_early_departure_before_midnight_stays_on_the_previous_day():
    # Scheduled 00:05, left 10 minutes early: 23:55 the day before.
    legs = run_pipeline(
        [make_leg("N1", "ORD", "DEN", "2026-03-10", "0005", dep_delay=-10)]
    )
    assert legs.loc[0, "actual_dep_utc"] == utc("2026-03-10 04:55")


def test_cancelled_flight_has_scheduled_but_no_actual_times():
    legs = run_pipeline(
        [make_leg("N1", "ORD", "DEN", "2026-03-10", "0900", cancelled=True)]
    )
    assert pd.notna(legs.loc[0, "sched_dep_utc"])
    assert pd.isna(legs.loc[0, "actual_dep_utc"])
    assert pd.isna(legs.loc[0, "actual_arr_utc"])
