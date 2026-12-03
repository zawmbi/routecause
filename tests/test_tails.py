"""Trap 3: blank and unusable tail values."""

import pandas as pd

from routecause.metrics import completion_factor
from routecause.tails import (
    TAIL_BLANK,
    TAIL_OK,
    TAIL_SIMULTANEOUS,
    add_tail_status,
    summarize_tail_status,
)
from routecause.timestamps import add_utc_timestamps
from tests.helpers import TEST_ZONES, make_leg, make_raw_flights, run_pipeline


def test_blank_tail_is_left_out_of_chains_and_counted():
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("", "ORD", "DEN", "2026-03-10", "0900", cancelled=True),
            make_leg(None, "ORD", "DEN", "2026-03-10", "1000", cancelled=True),
        ]
    )
    # The rows are still in the table.
    assert len(legs) == 3
    assert list(legs["tail_status"]) == [TAIL_OK, TAIL_BLANK, TAIL_BLANK]
    # Blank-tail rows get no chain.
    assert pd.notna(legs.loc[0, "chain_id"])
    assert pd.isna(legs.loc[1, "chain_id"])
    assert pd.isna(legs.loc[2, "chain_id"])
    # And the count of dropped rows is reported.
    summary = summarize_tail_status(legs).set_index("tail_status")
    assert summary.loc[TAIL_BLANK, "flights"] == 2


def test_blank_tails_are_never_chained_to_each_other():
    # Two blank-tail flights that happen to connect must not form a chain.
    legs = run_pipeline(
        [
            make_leg("", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("", "DEN", "SFO", "2026-03-10", "1200"),
        ]
    )
    assert legs["chain_id"].isna().all()


def test_cancelled_blank_tail_flights_still_count_in_completion_factor():
    # Four flights were scheduled. Two were cancelled, one of them with
    # a blank tail. Completion factor must be 2 of 4, not 2 of 3.
    legs = run_pipeline(
        [
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg("N1", "DEN", "ORD", "2026-03-10", "1200"),
            make_leg("N1", "ORD", "SFO", "2026-03-10", "1700", cancelled=True),
            make_leg("", "ORD", "EWR", "2026-03-10", "0900", cancelled=True),
        ]
    )
    result = completion_factor(legs)
    assert result["denominator"] == 4
    assert result["numerator"] == 2
    assert result["rate"] == 0.5
    # The cancellation count includes the blank-tail flight as well.
    assert int(legs["Cancelled"].sum()) == 2


def test_tail_values_are_uppercased_so_one_aircraft_is_one_chain():
    legs = run_pipeline(
        [
            make_leg("n346fr", "ORD", "DEN", "2026-03-10", "0800"),
            make_leg(" N346FR ", "DEN", "ORD", "2026-03-10", "1200"),
        ]
    )
    assert list(legs["Tail_Number"]) == ["N346FR", "N346FR"]
    assert legs.loc[0, "chain_id"] == legs.loc[1, "chain_id"]


def test_tail_value_with_many_simultaneous_flights_is_excluded():
    # One tail value flying ORD-DEN and SFO-EWR at the same moment.
    rows = [
        make_leg("N9", "ORD", "DEN", "2026-03-10", "0900", elapsed=180),
        make_leg("N9", "SFO", "EWR", "2026-03-10", "0800", elapsed=300),
        make_leg("N1", "ORD", "DEN", "2026-03-10", "0900", elapsed=180),
    ]
    flights = add_utc_timestamps(make_raw_flights(rows), TEST_ZONES)
    flights = add_tail_status(flights, overlap_threshold=1)
    assert list(flights["tail_status"]) == [TAIL_SIMULTANEOUS, TAIL_SIMULTANEOUS, TAIL_OK]


def test_tail_whose_flights_are_all_cancelled_is_flagged_not_dropped():
    legs = run_pipeline(
        [
            make_leg("N399", "ORD", "DEN", "2026-03-10", "0800", cancelled=True),
            make_leg("N399", "DEN", "ORD", "2026-03-10", "1200", cancelled=True),
            make_leg("N1", "ORD", "DEN", "2026-03-10", "0800"),
        ]
    )
    assert list(legs["tail_only_cancelled"]) == [True, True, False]
    assert list(legs["tail_status"]) == [TAIL_OK, TAIL_OK, TAIL_OK]
