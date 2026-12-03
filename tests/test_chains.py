"""Traps 6, 7 and 8, plus the chain-building and delay rules."""

import pandas as pd

from routecause.chains import (
    BREAK_AIRPORT_MISMATCH,
    BREAK_FIRST_LEG,
    BREAK_LONG_GROUND_GAP,
    BREAK_OVERLAP,
    BREAK_PREVIOUS_CANCELLED,
    BREAK_PREVIOUS_DIVERTED,
    BREAK_SCHEDULED_BEFORE_ARRIVAL,
    BREAK_THIS_CANCELLED,
    NO_BREAK,
    propagated_delay_minutes,
)
from routecause.trace import trace_back
from tests.helpers import make_leg, run_pipeline

CAUSES_40_CARRIER = {
    "CarrierDelay": 40,
    "WeatherDelay": 0,
    "NASDelay": 0,
    "SecurityDelay": 0,
    "LateAircraftDelay": 0,
}


def test_connected_legs_form_one_chain():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
            make_leg("N1", "DEN", "SFO", "2026-03-10", "1100", elapsed=120),
            make_leg("N1", "SFO", "ORD", "2026-03-10", "1400", elapsed=240),
        ]
    )
    assert legs["chain_id"].nunique() == 1
    assert list(legs["leg_seq"]) == [1, 2, 3]
    assert list(legs["break_reason"]) == [BREAK_FIRST_LEG, NO_BREAK, NO_BREAK]


def test_legs_are_ordered_by_scheduled_departure_not_file_order():
    legs = run_pipeline(
        [
            make_leg("N1", "DEN", "SFO", "2026-03-10", "1100", elapsed=120),
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
        ]
    )
    assert legs.loc[1, "leg_seq"] == 1
    assert legs.loc[0, "leg_seq"] == 2


def test_turn_times_are_measured_in_utc():
    # ORD 08:00 CDT + 120 min arrives 15:00 UTC. DEN 10:00 MDT is 16:00
    # UTC. Scheduled turn is 60 minutes. Local clocks would say 0.
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120, arr_delay=20
            ),
            make_leg("N1", "DEN", "SFO", "2026-03-10", "1000", dep_delay=5),
        ]
    )
    assert legs.loc[1, "sched_turn_minutes"] == 60
    # Arrived 20 late, left 5 late: the actual turn was 45 minutes.
    assert legs.loc[1, "actual_turn_minutes"] == 45


def test_cancelled_leg_breaks_the_chain_and_is_marked():
    # Trap 6.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1100", cancelled=True),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1400"),
        ]
    )
    assert list(legs["break_reason"]) == [
        BREAK_FIRST_LEG,
        BREAK_THIS_CANCELLED,
        BREAK_PREVIOUS_CANCELLED,
    ]
    assert legs["chain_id"].nunique() == 3
    # The cancelled leg has no delay numbers at all.
    assert pd.isna(legs.loc[1, "propagated_delay"])
    assert pd.isna(legs.loc[1, "new_delay"])


def test_diverted_leg_breaks_the_chain_after_it_and_is_marked():
    # Trap 6: the diverted leg did depart from where the aircraft was,
    # so it stays linked to the leg before it. Where it ended up is not
    # reliable, so the NEXT leg starts a new chain.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("N1", "DEN", "SFO", "2026-03-10", "1100", diverted=True),
            make_leg("N1", "SFO", "ORD", "2026-03-10", "1500"),
        ]
    )
    assert list(legs["break_reason"]) == [
        BREAK_FIRST_LEG,
        NO_BREAK,
        BREAK_PREVIOUS_DIVERTED,
    ]
    # A diverted leg has no arrival delay, so no new delay is claimed.
    assert pd.isna(legs.loc[1, "new_delay"])
    assert legs.loc[2, "propagated_delay"] == 0


def test_chain_continues_across_carrier_codes():
    # Trap 7: the same tail under a regional code and a mainline code is
    # still one aircraft and one chain.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", carrier="OO"),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1100", carrier="UA"),
        ]
    )
    assert legs.loc[0, "chain_id"] == legs.loc[1, "chain_id"]
    assert legs.loc[1, "break_reason"] == NO_BREAK


def test_airport_mismatch_breaks_the_chain_and_is_visible():
    # Trap 8: the aircraft arrives in Denver and next departs from San
    # Francisco. The break is labelled, not hidden.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", arr_delay=60),
            make_leg("N1", "SFO", "ORD", "2026-03-10", "1300", dep_delay=60),
        ]
    )
    assert legs.loc[1, "break_reason"] == BREAK_AIRPORT_MISMATCH
    assert legs.loc[0, "chain_id"] != legs.loc[1, "chain_id"]
    # No delay is carried across the break.
    assert legs.loc[1, "propagated_delay"] == 0
    assert pd.isna(legs.loc[1, "ground_absorbed"])


def test_renamed_airport_does_not_break_the_chain():
    # BTS renamed Palm Beach from PBI to DJT in August 2026. An aircraft
    # that lands at PBI and departs from DJT has not moved.
    legs = run_pipeline(
        [
            make_leg("N1", "EWR", "PBI", "2026-07-31", "2000", elapsed=180),
            make_leg("N1", "DJT", "EWR", "2026-08-01", "0600", elapsed=180),
        ]
    )
    assert legs.loc[1, "break_reason"] == NO_BREAK
    assert legs.loc[0, "chain_id"] == legs.loc[1, "chain_id"]


def test_ground_gap_over_eight_hours_starts_a_new_chain():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
            # Arrives 09:00 Denver time. Next departure 17:01: 481 minutes.
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1701"),
        ]
    )
    assert legs.loc[1, "break_reason"] == BREAK_LONG_GROUND_GAP


def test_ground_gap_of_exactly_eight_hours_stays_linked():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1700"),
        ]
    )
    assert legs.loc[1, "break_reason"] == NO_BREAK


def test_overlapping_leg_breaks_the_chain_and_is_marked():
    # The second leg is recorded as departing before the first arrived.
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120, arr_delay=90
            ),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1000", dep_delay=0),
        ]
    )
    assert legs.loc[1, "break_reason"] == BREAK_OVERLAP
    assert pd.isna(legs.loc[1, "actual_turn_minutes"])


def test_leg_scheduled_before_the_previous_arrival_breaks_the_chain():
    # Trap 8: the aircraft arrives in Denver on time at 09:00 local and
    # then flies a departure that was scheduled for 08:30 and left 75
    # minutes late. The actual times are possible, but the schedule was
    # not built around this aircraft. The break is labelled.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
            make_leg(
                "N1", "DEN", "SFO", "2026-03-10", "0830", dep_delay=75, arr_delay=75
            ),
        ]
    )
    assert legs.loc[1, "break_reason"] == BREAK_SCHEDULED_BEFORE_ARRIVAL
    assert legs.loc[1, "propagated_delay"] == 0
    assert legs.loc[1, "new_delay"] == 75


def test_first_departure_of_day_skips_a_cancelled_first_leg():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0600", cancelled=True),
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0900"),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1300"),
            make_leg("N1", "ORD", "SFO", "2026-03-11", "0700"),
        ]
    )
    assert list(legs["is_first_departure_of_day"]) == [False, True, False, True]


def test_propagated_delay_formula():
    dep_delay = pd.Series([30.0, 30.0, 10.0, 30.0, -5.0, 30.0])
    prev_arr_delay = pd.Series([50.0, 50.0, 50.0, -10.0, 50.0, 50.0])
    slack = pd.Series([0.0, 35.0, 0.0, 0.0, 0.0, 80.0])
    result = propagated_delay_minutes(dep_delay, prev_arr_delay, slack)
    expected = [
        30.0,  # Inbound 50 late, no slack: capped at this leg's 30.
        15.0,  # Slack takes 35 of the 50 inbound minutes.
        10.0,  # Cannot inherit more than the leg's own departure delay.
        0.0,  # Inbound aircraft was early: nothing to inherit.
        0.0,  # This leg left early: nothing inherited.
        0.0,  # Slack was larger than the inbound delay.
    ]
    assert list(result) == expected


def test_negative_slack_does_not_inflate_inherited_delay():
    # Scheduled turn shorter than the minimum turn. The inbound aircraft
    # was 10 late, so at most 10 minutes can be inherited.
    result = propagated_delay_minutes(
        pd.Series([40.0]), pd.Series([10.0]), pd.Series([-20.0])
    )
    assert list(result) == [10.0]


def test_new_delay_is_arrival_delay_minus_propagated_delay():
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0800", dep_delay=40, arr_delay=40
            ),
            make_leg(
                "N1", "DEN", "SFO", "2026-03-10", "1100", dep_delay=30, arr_delay=45
            ),
        ]
    )
    second = legs.loc[1]
    assert second["new_delay"] == second["ArrDelay"] - second["propagated_delay"]
    # The first leg starts the chain, so all 40 minutes are new there.
    assert legs.loc[0, "propagated_delay"] == 0
    assert legs.loc[0, "new_delay"] == 40


def test_ground_and_air_absorption():
    legs = run_pipeline(
        [
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0800", dep_delay=40, arr_delay=40
            ),
            # Arrived 40 late, left 25 late: 15 made up on the ground.
            # Left 25 late, arrived 10 late: 15 made up in the air.
            make_leg(
                "N1", "DEN", "SFO", "2026-03-10", "1100", dep_delay=25, arr_delay=10
            ),
        ]
    )
    assert legs.loc[1, "ground_absorbed"] == 15
    assert legs.loc[1, "air_absorbed"] == 15
    # The first leg has no previous leg, so no ground figure.
    assert pd.isna(legs.loc[0, "ground_absorbed"])
    assert legs.loc[0, "air_absorbed"] == 0


def test_trace_back_reports_the_leg_where_delay_first_appeared():
    legs = run_pipeline(
        [
            make_leg("N1", "EWR", "ORD", "2026-03-10", "0600", elapsed=150),
            make_leg(
                "N1",
                "ORD",
                "DEN",
                "2026-03-10",
                "0900",
                elapsed=150,
                dep_delay=40,
                arr_delay=40,
                causes=CAUSES_40_CARRIER,
            ),
            make_leg(
                "N1", "DEN", "SFO", "2026-03-10", "1200", dep_delay=10, arr_delay=10
            ),
        ]
    )
    chain_id = legs.loc[2, "chain_id"]
    trace = trace_back(legs, chain_id, leg_seq=3)
    # The last leg inherited its delay. The delay first appears on leg 2,
    # out of ORD. Leg 1 was on time and is not reported.
    assert list(trace["leg_seq"]) == [2]
    assert trace.loc[0, "origin"] == "ORD"
    assert trace.loc[0, "reported_causes"] == "CarrierDelay 40"
