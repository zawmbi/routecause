"""Validation numbers for the rebuilt chains. All descriptive."""

import pandas as pd

from routecause.causes import CAUSE_REPORTED
from routecause.chains import sort_legs_by_tail_and_schedule
from routecause.tails import TAIL_STATUSES_IN_CHAINS
from routecause.timestamps import hhmm_to_minutes
from routecause.timezones import utc_to_local_text


def airport_continuity(flights):
    """Share of consecutive legs where destination equals the next origin."""
    legs = flights[flights["tail_status"].isin(TAIL_STATUSES_IN_CHAINS)]
    legs = sort_legs_by_tail_and_schedule(legs)
    by_tail = legs.groupby("aircraft_id", sort=False)

    # Compared by AirportID because an airport code can change.
    previous_dest = by_tail["DestAirportID"].shift(1)
    previous_cancelled = by_tail["Cancelled"].shift(1)
    previous_diverted = by_tail["Diverted"].shift(1)

    has_previous = previous_dest.notna()
    matches = (previous_dest == legs["OriginAirportID"]).fillna(False).astype(bool)

    all_pairs = int(has_previous.sum())
    all_matching = int((matches & has_previous).sum())

    # A second view that leaves out pairs touching a cancelled or
    # diverted leg, where a mismatch is expected.
    both_flown_normally = (
        has_previous
        & ~legs["Cancelled"]
        & ~legs["Diverted"]
        & ~previous_cancelled.fillna(False).astype(bool)
        & ~previous_diverted.fillna(False).astype(bool)
    )
    flown_pairs = int(both_flown_normally.sum())
    flown_matching = int((matches & both_flown_normally).sum())

    return {
        "all_pairs": all_pairs,
        "all_matching": all_matching,
        "all_share": all_matching / all_pairs,
        "flown_pairs": flown_pairs,
        "flown_matching": flown_matching,
        "flown_share": flown_matching / flown_pairs,
    }


def turn_time_checks(flights):
    """Inside chains there must be no negative turns and no overlaps."""
    linked = flights[flights["is_chain_start"] == False]  # noqa: E712
    return {
        "linked_legs": len(linked),
        "negative_scheduled_turns": int((linked["sched_turn_minutes"] < 0).sum()),
        "negative_actual_turns": int((linked["actual_turn_minutes"] < 0).sum()),
        "break_reason_counts": flights["break_reason"].value_counts(dropna=False),
    }


def propagated_versus_late_aircraft(flights):
    """Compare computed propagated minutes with reported LateAircraftDelay.

    Only linked legs with reported causes are compared. A strong
    relationship is expected, not equality: the airline's figure comes
    from its own records and rules.
    """
    comparable = flights[
        (flights["cause_status"] == CAUSE_REPORTED)
        & (flights["is_chain_start"] == False)  # noqa: E712
        & flights["propagated_delay"].notna()
    ]
    computed = comparable["propagated_delay"]
    reported = comparable["LateAircraftDelay"]
    difference = computed - reported

    return {
        "legs_compared": len(comparable),
        "pearson_correlation": float(computed.corr(reported, method="pearson")),
        # Spearman is the Pearson correlation of the ranks. It shows whether
        # the two numbers rise together, without assuming a straight line.
        "spearman_correlation": float(
            computed.rank().corr(reported.rank(), method="pearson")
        ),
        "difference_percentiles": difference.quantile([0.05, 0.25, 0.5, 0.75, 0.95]),
        "share_within_5_minutes": float((difference.abs() <= 5).mean()),
        "share_within_15_minutes": float((difference.abs() <= 15).mean()),
        "both_zero": int(((computed == 0) & (reported == 0)).sum()),
        "both_positive": int(((computed > 0) & (reported > 0)).sum()),
        "computed_only": int(((computed > 0) & (reported == 0)).sum()),
        "reported_only": int(((computed == 0) & (reported > 0)).sum()),
    }


def clock_minutes_from_text(local_text):
    """Minutes after midnight from 'YYYY-MM-DD HH:MM' text."""
    hours = pd.to_numeric(local_text.str.slice(11, 13), errors="coerce")
    minutes = pd.to_numeric(local_text.str.slice(14, 16), errors="coerce")
    return hours * 60 + minutes


def share_of_matching_clock_times(built_utc, zone_names, reported_hhmm):
    """How often a built timestamp, shown in local time, equals the clock
    time BTS reported. 2400 and 0000 are the same minute."""
    built_local = utc_to_local_text(built_utc, zone_names)
    built_minutes = clock_minutes_from_text(built_local)
    reported_minutes = hhmm_to_minutes(reported_hhmm) % 1440

    can_compare = built_minutes.notna() & reported_minutes.notna()
    matches = built_minutes[can_compare] == reported_minutes[can_compare]
    return {
        "compared": int(can_compare.sum()),
        "matching": int(matches.sum()),
        "share": float(matches.mean()),
    }


def timestamp_cross_checks(flights):
    """Check the built timestamps against the clock times in the file.

    The pipeline reads only CRSDepTime. The other three clock columns
    were never used to build anything, so they are an independent check
    on the time zone table and the minute arithmetic.
    """
    return {
        "scheduled_arrival_vs_CRSArrTime": share_of_matching_clock_times(
            flights["sched_arr_utc"], flights["dest_tz"], flights["CRSArrTime"]
        ),
        "actual_departure_vs_DepTime": share_of_matching_clock_times(
            flights["actual_dep_utc"], flights["origin_tz"], flights["DepTime"]
        ),
        "actual_arrival_vs_ArrTime": share_of_matching_clock_times(
            flights["actual_arr_utc"], flights["dest_tz"], flights["ArrTime"]
        ),
    }
