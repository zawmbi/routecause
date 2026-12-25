"""A tail value that two aircraft are flying under.

Every test here passes overlap_threshold=1, so one pair of simultaneous
flights is enough for the tail value to be treated as shared.
"""

import pandas as pd

from routecause.airports import miles_between
from routecause.chains import (
    BREAK_AIRCRAFT_UNCERTAIN,
    BREAK_AIRPORT_MISMATCH,
    BREAK_FIRST_LEG,
    NO_BREAK,
)
from routecause.tails import TAIL_BLANK, TAIL_OK, TAIL_SIMULTANEOUS, TAIL_SPLIT
from tests.helpers import COORDINATES_BY_CODE, make_leg, run_pipeline


def test_two_aircraft_under_one_tail_value_get_their_own_chains():
    # One aircraft flies Newark - Palm Beach - Newark. At the same time
    # another flies San Francisco - Phoenix - San Francisco.
    legs = run_pipeline(
        [
            make_leg("N9", "EWR", "PBI", "2026-03-10", "0800", elapsed=180),
            make_leg("N9", "SFO", "PHX", "2026-03-10", "0600", elapsed=120),
            make_leg("N9", "PBI", "EWR", "2026-03-10", "1300", elapsed=180),
            make_leg("N9", "PHX", "SFO", "2026-03-10", "0930", elapsed=120),
        ],
        overlap_threshold=1,
    )
    assert list(legs["tail_status"]) == [TAIL_SPLIT] * 4
    # The Newark aircraft is seen first, so it is A.
    assert list(legs["aircraft_id"]) == ["N9_A", "N9_B", "N9_A", "N9_B"]
    assert list(legs["break_reason"]) == [
        BREAK_FIRST_LEG,
        BREAK_FIRST_LEG,
        NO_BREAK,
        NO_BREAK,
    ]
    assert legs.loc[0, "chain_id"] == legs.loc[2, "chain_id"]
    assert legs.loc[1, "chain_id"] == legs.loc[3, "chain_id"]
    assert legs.loc[0, "chain_id"] != legs.loc[1, "chain_id"]
    # The reported tail value is left as it was.
    assert list(legs["Tail_Number"]) == ["N9"] * 4
    # Each aircraft has its own first departure of the day.
    assert list(legs["is_first_departure_of_day"]) == [True, True, False, False]


def test_delay_is_inherited_within_each_split_aircraft_only():
    # The Newark aircraft runs 60 minutes late all day. The San Francisco
    # aircraft is on time. No delay crosses from one to the other.
    legs = run_pipeline(
        [
            make_leg(
                "N9", "EWR", "PBI", "2026-03-10", "0800", elapsed=180,
                dep_delay=60, arr_delay=60,
            ),
            make_leg("N9", "SFO", "PHX", "2026-03-10", "0600", elapsed=120),
            make_leg(
                "N9", "PBI", "EWR", "2026-03-10", "1300", elapsed=180,
                dep_delay=60, arr_delay=60,
            ),
            make_leg("N9", "PHX", "SFO", "2026-03-10", "0930", elapsed=120),
        ],
        overlap_threshold=1,
    )
    assert legs.loc[2, "prev_arr_delay"] == 60
    assert legs.loc[2, "propagated_delay"] > 0
    assert legs.loc[3, "prev_arr_delay"] == 0
    assert legs.loc[3, "propagated_delay"] == 0


def test_both_aircraft_at_one_airport_breaks_the_chain_and_is_marked():
    # Both aircraft land in Denver, then two flights leave Denver. The
    # data cannot say which aircraft took which flight.
    legs = run_pipeline(
        [
            make_leg("N9", "ORD", "DEN", "2026-03-10", "0800", elapsed=150),
            make_leg("N9", "SFO", "DEN", "2026-03-10", "0700", elapsed=150),
            make_leg("N9", "DEN", "EWR", "2026-03-10", "1130", elapsed=210, dep_delay=20),
            make_leg("N9", "DEN", "PHX", "2026-03-10", "1200", elapsed=100, dep_delay=20),
        ],
        overlap_threshold=1,
    )
    assert list(legs["tail_status"]) == [TAIL_SPLIT] * 4
    assert list(legs["aircraft_uncertain"]) == [False, False, True, True]
    assert legs.loc[2, "break_reason"] == BREAK_AIRCRAFT_UNCERTAIN
    assert legs.loc[3, "break_reason"] == BREAK_AIRCRAFT_UNCERTAIN
    # No delay is carried across the break, and no turn time is claimed.
    assert legs.loc[2, "propagated_delay"] == 0
    assert legs.loc[3, "propagated_delay"] == 0
    assert pd.isna(legs.loc[2, "sched_turn_minutes"])
    # The two flights out are still given to different aircraft.
    assert legs.loc[2, "aircraft_id"] != legs.loc[3, "aircraft_id"]


def test_unrecorded_move_goes_to_the_nearest_aircraft():
    # One aircraft is in Palm Beach and one in Phoenix. A flight then
    # leaves Denver with no record of how an aircraft got there. Phoenix
    # is much nearer, so it is taken to be the Phoenix aircraft.
    legs = run_pipeline(
        [
            make_leg("N9", "EWR", "PBI", "2026-03-10", "0800", elapsed=180),
            make_leg("N9", "SFO", "PHX", "2026-03-10", "0600", elapsed=120),
            make_leg("N9", "DEN", "ORD", "2026-03-10", "1300", elapsed=150),
        ],
        overlap_threshold=1,
    )
    assert legs.loc[2, "aircraft_id"] == legs.loc[1, "aircraft_id"]
    # The gap in the aircraft's history is still labelled.
    assert legs.loc[2, "break_reason"] == BREAK_AIRPORT_MISMATCH


def test_tail_value_needing_three_aircraft_stays_excluded():
    # Three flights in the air at once cannot be two aircraft.
    legs = run_pipeline(
        [
            make_leg("N9", "ORD", "DEN", "2026-03-10", "0800", elapsed=120),
            make_leg("N9", "SFO", "PHX", "2026-03-10", "0630", elapsed=120),
            make_leg("N9", "EWR", "PBI", "2026-03-10", "1000", elapsed=180),
        ],
        overlap_threshold=1,
    )
    assert list(legs["tail_status"]) == [TAIL_SIMULTANEOUS] * 3
    assert legs["aircraft_id"].isna().all()
    assert legs["chain_id"].isna().all()
    assert not legs["aircraft_uncertain"].any()
    # The flights are still in the table.
    assert len(legs) == 3


def test_ordinary_tail_value_is_its_own_aircraft_id():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("", "ORD", "DEN", "2026-03-10", "0900", cancelled=True),
        ]
    )
    assert list(legs["tail_status"]) == [TAIL_OK, TAIL_BLANK]
    assert legs.loc[0, "aircraft_id"] == "N1"
    assert pd.isna(legs.loc[1, "aircraft_id"])
    assert not legs["aircraft_uncertain"].any()


def test_miles_between_two_airports():
    # Chicago O'Hare to Denver is about 888 miles.
    distance = miles_between(COORDINATES_BY_CODE["ORD"], COORDINATES_BY_CODE["DEN"])
    assert 880 < distance < 895
    assert miles_between(COORDINATES_BY_CODE["ORD"], COORDINATES_BY_CODE["ORD"]) == 0
