"""Tracing every late arrival back to the legs where its delay appeared."""

import numpy as np
import pandas as pd

from routecause.delay_sources import (
    check_minutes_add_up,
    scheduled_departure_hour,
    summarize_sources,
    trace_all_delays,
)
from routecause.trace import trace_back
from tests.helpers import make_leg, run_pipeline


def make_chain_legs(rows):
    """A small legs table with only the columns the tracing reads.

    Each row is (chain_id, leg_seq, origin, arr_delay, propagated_delay).
    The numbers are written out by hand so each test can be checked on
    paper, without going through the minimum-turn rules.
    """
    legs = pd.DataFrame(
        rows,
        columns=["chain_id", "leg_seq", "Origin", "ArrDelay", "propagated_delay"],
    )
    legs["chain_id"] = legs["chain_id"].astype("string")
    legs["leg_seq"] = legs["leg_seq"].astype("Int64")
    legs["new_delay"] = legs["ArrDelay"] - legs["propagated_delay"]
    # The previous leg's arrival delay, empty on the first leg of a chain.
    legs["prev_arr_delay"] = legs.groupby("chain_id")["ArrDelay"].shift(1)
    return legs


def minutes_by_source(delay_sources, chain_id, leg_seq):
    """{source_leg_seq: minutes} for one late flight."""
    rows = delay_sources[
        (delay_sources["chain_id"] == chain_id) & (delay_sources["leg_seq"] == leg_seq)
    ]
    result = {}
    for source_leg_seq, minutes in zip(rows["source_leg_seq"], rows["minutes"]):
        result[int(source_leg_seq)] = float(minutes)
    return result


# Leg 1 arrives 40 late, all new. Leg 2 inherits all 40 and adds 20.
# Leg 3 inherits 30 of leg 2's 60 and adds nothing.
THREE_LEG_CHAIN = [
    ("N1-001", 1, "ORD", 40.0, 0.0),
    ("N1-001", 2, "DEN", 60.0, 40.0),
    ("N1-001", 3, "SFO", 30.0, 30.0),
]


def test_delay_new_on_a_leg_has_that_leg_as_its_source():
    delay_sources = trace_all_delays(make_chain_legs(THREE_LEG_CHAIN))
    assert minutes_by_source(delay_sources, "N1-001", 1) == {1: 40.0}


def test_inherited_minutes_are_traced_to_the_previous_leg():
    delay_sources = trace_all_delays(make_chain_legs(THREE_LEG_CHAIN))
    # 40 inherited from leg 1, 20 new on leg 2 itself.
    assert minutes_by_source(delay_sources, "N1-001", 2) == {1: 40.0, 2: 20.0}


def test_partly_absorbed_delay_is_split_in_proportion():
    delay_sources = trace_all_delays(make_chain_legs(THREE_LEG_CHAIN))
    # Leg 3 inherited half of leg 2's 60 minutes. Leg 2's delay was 40
    # from leg 1 and 20 of its own, so half of each: 20 and 10.
    assert minutes_by_source(delay_sources, "N1-001", 3) == {1: 20.0, 2: 10.0}
    rows = delay_sources[delay_sources["leg_seq"] == 3]
    assert list(rows["legs_back"]) == [1, 2]


def test_flight_that_made_up_time_did_not_arrive_with_all_it_inherited():
    # Leg 2 inherited 40 at departure, then made up 15 in the air and
    # arrived 25 late. Only 25 minutes are traced, all to leg 1.
    legs = make_chain_legs(
        [
            ("N1-001", 1, "ORD", 40.0, 0.0),
            ("N1-001", 2, "DEN", 25.0, 40.0),
        ]
    )
    delay_sources = trace_all_delays(legs)
    assert minutes_by_source(delay_sources, "N1-001", 2) == {1: 25.0}


def test_on_time_and_early_arrivals_have_no_rows():
    legs = make_chain_legs(
        [
            ("N1-001", 1, "ORD", 40.0, 0.0),
            # Inherited 20 at departure but arrived 5 early.
            ("N1-001", 2, "DEN", -5.0, 20.0),
            ("N1-001", 3, "SFO", 0.0, 0.0),
        ]
    )
    delay_sources = trace_all_delays(legs)
    assert minutes_by_source(delay_sources, "N1-001", 2) == {}
    assert minutes_by_source(delay_sources, "N1-001", 3) == {}


def test_nothing_is_traced_across_a_chain_break():
    legs = make_chain_legs(
        [
            ("N1-001", 1, "ORD", 50.0, 0.0),
            # A new chain. Its first leg inherits nothing by definition.
            ("N1-002", 1, "DEN", 50.0, 0.0),
            ("N1-002", 2, "SFO", 50.0, 50.0),
        ]
    )
    delay_sources = trace_all_delays(legs)
    assert minutes_by_source(delay_sources, "N1-002", 1) == {1: 50.0}
    assert minutes_by_source(delay_sources, "N1-002", 2) == {1: 50.0}
    assert set(delay_sources["chain_id"]) == {"N1-001", "N1-002"}
    assert len(delay_sources) == 3


def test_legs_with_no_arrival_delay_are_skipped_not_counted_as_zero():
    # A diverted leg has no ArrDelay. A flight outside any chain has no
    # chain_id. Neither gets a row, and neither stops the others.
    legs = make_chain_legs(
        [
            ("N1-001", 1, "ORD", 30.0, 0.0),
            ("N1-001", 2, "DEN", np.nan, 30.0),
            (pd.NA, pd.NA, "EWR", 45.0, np.nan),
        ]
    )
    delay_sources = trace_all_delays(legs)
    assert len(delay_sources) == 1
    assert minutes_by_source(delay_sources, "N1-001", 1) == {1: 30.0}


def test_no_late_flights_gives_an_empty_table():
    legs = make_chain_legs([("N1-001", 1, "ORD", -3.0, 0.0)])
    delay_sources = trace_all_delays(legs)
    assert len(delay_sources) == 0
    assert list(delay_sources.columns) == [
        "chain_id",
        "leg_seq",
        "source_leg_seq",
        "legs_back",
        "minutes",
    ]


def test_traced_minutes_add_up_to_each_arrival_delay():
    legs = make_chain_legs(THREE_LEG_CHAIN)
    delay_sources = trace_all_delays(legs)
    result = check_minutes_add_up(delay_sources, legs)
    assert result == {"late_arrivals": 3, "matching": 3}


def test_summary_counts_new_minutes_and_passed_on_minutes_per_source_airport():
    legs = make_chain_legs(THREE_LEG_CHAIN)
    delay_sources = trace_all_delays(legs)
    summary = summarize_sources(delay_sources, legs, "Origin").set_index("Origin")

    # The leg out of ORD: 40 new minutes on its own arrival. Leg 2 then
    # inherited 40 of them and leg 3 inherited 20.
    assert summary.loc["ORD", "flights"] == 1
    assert summary.loc["ORD", "flights_starting_delay"] == 1
    assert summary.loc["ORD", "new_delay_minutes"] == 40
    assert summary.loc["ORD", "later_flights_delayed"] == 2
    assert summary.loc["ORD", "passed_on_minutes"] == 60
    assert summary.loc["ORD", "passed_on_per_new_minute"] == 1.5

    # The leg out of DEN: 20 new minutes, 10 of them inherited by leg 3.
    assert summary.loc["DEN", "new_delay_minutes"] == 20
    assert summary.loc["DEN", "passed_on_minutes"] == 10

    # The leg out of SFO added nothing. It is still listed, with its
    # sample size, and the ratio is left empty.
    assert summary.loc["SFO", "flights"] == 1
    assert summary.loc["SFO", "flights_starting_delay"] == 0
    assert summary.loc["SFO", "new_delay_minutes"] == 0
    assert pd.isna(summary.loc["SFO", "passed_on_per_new_minute"])


def test_scheduled_departure_hour_reads_local_hhmm():
    clock_times = pd.array(["0005", "0930", "2359", "2400"], dtype="string")
    legs = pd.DataFrame({"CRSDepTime": clock_times})
    assert list(scheduled_departure_hour(legs)) == [0, 9, 23, 0]


def test_whole_pipeline_agrees_with_the_one_flight_trace():
    # The same example as the trace_back test: delay appears on leg 2
    # out of ORD and is inherited by leg 3.
    legs = run_pipeline(
        [
            make_leg("N1", "EWR", "ORD", "2026-03-10", "0600", elapsed=150),
            make_leg(
                "N1", "ORD", "DEN", "2026-03-10", "0900", elapsed=150,
                dep_delay=40, arr_delay=40,
            ),
            make_leg(
                "N1", "DEN", "SFO", "2026-03-10", "1200", dep_delay=10, arr_delay=10
            ),
        ]
    )
    delay_sources = trace_all_delays(legs)
    chain_id = legs.loc[2, "chain_id"]

    one_flight = trace_back(legs, chain_id, leg_seq=3)
    assert list(one_flight["leg_seq"]) == [2]
    assert minutes_by_source(delay_sources, chain_id, 3) == {2: 10.0}

    result = check_minutes_add_up(delay_sources, legs)
    assert result["late_arrivals"] == 2
    assert result["matching"] == 2
