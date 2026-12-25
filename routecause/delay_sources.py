"""Trace every late arrival back to the legs where its delay first appeared.

trace.py walks back from one chosen flight. This module does the same
walk for every flight at once, and keeps count of the minutes.

The leg where minutes first appeared is called the SOURCE leg. The
result has one row per late flight and source leg:

    chain_id, leg_seq   the late flight
    source_leg_seq      the leg, in the same chain, where the minutes
                        first appeared
    legs_back           how many legs earlier that was (0 = the late
                        flight itself)
    minutes             how many of the late flight's arrival-delay
                        minutes first appeared there

How the minutes are counted:

  - A late flight's arrival delay is split into minutes inherited from
    the previous leg and minutes new on this leg. The inherited part is
    propagated_delay, but never more than the arrival delay: a flight
    that made up time in the air did not arrive with all it inherited.

  - The inherited minutes are followed into the previous leg, whose own
    arrival delay was itself part inherited and part new. They are split
    in the same proportion. Say the previous leg arrived 60 late, 40
    inherited and 20 new, and this leg inherited 30 of those 60. Then 20
    are followed further back and 10 are counted as starting on the
    previous leg. The data cannot say WHICH minutes the ground time
    absorbed, so an even share is the neutral choice.

  - The walk stops at the first leg of a chain. Delay there is counted
    as starting there, because the aircraft's earlier history could not
    be followed. Some of it will really have come from further back.

A source leg is where delay appeared, not what caused it.
"""

import numpy as np
import pandas as pd

from routecause.timestamps import hhmm_to_minutes

SOURCE_COLUMNS = ["chain_id", "leg_seq", "source_leg_seq", "legs_back", "minutes"]

# Traced minutes are fractions, so the check allows for rounding.
MATCH_TOLERANCE_MINUTES = 0.01


def split_arrival_delay(legs):
    """Split each late arrival into inherited minutes and new minutes.

    Returns two Series. Where ArrDelay is above zero they add up to it.
    Everywhere else (on time, early, cancelled, diverted) both are zero.
    """
    is_late = legs["ArrDelay"] > 0

    inherited = np.minimum(legs["propagated_delay"], legs["ArrDelay"])
    inherited = inherited.where(is_late, 0.0).fillna(0.0).clip(lower=0)

    new_here = (legs["ArrDelay"] - inherited).where(is_late, 0.0)
    return inherited, new_here


def trace_all_delays(legs):
    """Build the table of late flights and their source legs."""
    chained = legs[legs["chain_id"].notna()]
    # In this order the row above a linked leg is its previous leg.
    chained = chained.sort_values(["chain_id", "leg_seq"])
    inherited, new_here = split_arrival_delay(chained)

    # The share of the previous leg's arrival delay that this leg
    # inherited. It is zero on the first leg of every chain, which is
    # what stops minutes from crossing from one chain into the next.
    share_inherited = inherited / chained["prev_arr_delay"]
    share_inherited = share_inherited.where(inherited > 0, 0.0).to_numpy(dtype=float)

    row_numbers = np.arange(len(chained))
    pieces = []

    # Start with the minutes that are new on each leg (0 legs back). Each
    # pass then hands them to the next leg along, scaled down by the
    # share that leg inherited. A pass with nothing left ends the walk.
    minutes = new_here.to_numpy(dtype=float)
    legs_back = 0
    while (minutes > 0).any():
        has_minutes = minutes > 0
        pieces.append(
            pd.DataFrame(
                {
                    "late_row": row_numbers[has_minutes],
                    "source_row": row_numbers[has_minutes] - legs_back,
                    "legs_back": legs_back,
                    "minutes": minutes[has_minutes],
                }
            )
        )
        minutes_on_previous_leg = np.zeros(len(minutes))
        minutes_on_previous_leg[1:] = minutes[:-1]
        minutes = minutes_on_previous_leg * share_inherited
        legs_back = legs_back + 1

    if len(pieces) == 0:
        return pd.DataFrame(columns=SOURCE_COLUMNS)

    traced = pd.concat(pieces, ignore_index=True)
    chain_ids = chained["chain_id"].to_numpy()
    leg_seqs = chained["leg_seq"].to_numpy(dtype="int64")
    delay_sources = pd.DataFrame(
        {
            "chain_id": pd.array(chain_ids[traced["late_row"]], dtype="string"),
            "leg_seq": leg_seqs[traced["late_row"]],
            "source_leg_seq": leg_seqs[traced["source_row"]],
            "legs_back": traced["legs_back"].to_numpy(),
            "minutes": traced["minutes"].to_numpy(),
        }
    )
    delay_sources = delay_sources.sort_values(["chain_id", "leg_seq", "legs_back"])
    return delay_sources.reset_index(drop=True)


def check_minutes_add_up(delay_sources, legs):
    """Count late arrivals whose traced minutes add up to their ArrDelay.

    Every late arrival in a chain should match. Returns both counts so
    the caller can show them.
    """
    late = legs[legs["chain_id"].notna() & (legs["ArrDelay"] > 0)]
    traced = delay_sources.groupby(["chain_id", "leg_seq"], as_index=False)["minutes"].sum()
    compared = late[["chain_id", "leg_seq", "ArrDelay"]].merge(
        traced, on=["chain_id", "leg_seq"], how="left"
    )
    difference = (compared["minutes"].fillna(0.0) - compared["ArrDelay"]).abs()
    return {
        "late_arrivals": len(compared),
        "matching": int((difference <= MATCH_TOLERANCE_MINUTES).sum()),
    }


def scheduled_departure_hour(legs):
    """Local scheduled departure hour, 0 to 23. BTS writes midnight as 2400."""
    hour = hhmm_to_minutes(legs["CRSDepTime"]) // 60 % 24
    return hour.astype("Int64")


def add_source_leg_facts(delay_sources, legs, columns):
    """Attach columns of the SOURCE leg to each row of the traced table."""
    facts = legs.loc[legs["chain_id"].notna(), ["chain_id", "leg_seq"] + columns]
    facts = facts.rename(columns={"leg_seq": "source_leg_seq"})
    facts["source_leg_seq"] = facts["source_leg_seq"].astype("int64")
    return delay_sources.merge(facts, on=["chain_id", "source_leg_seq"], how="left")


def summarize_sources(delay_sources, legs, group_column):
    """For each group of source legs, the delay that started there.

    group_column is a column of the legs table, read from the source leg:
    "Origin" groups by the airport the source leg departed from.

    Output columns:
        flights                 arrivals in the group that are in a chain
                                (the sample size)
        flights_starting_delay  of those, flights where new delay appeared
        new_delay_minutes       the new delay on those flights' own arrivals
        later_flights_delayed   later flights that inherited some of it
        passed_on_minutes       the minutes those later flights inherited
        passed_on_per_new_minute
    """
    with_group = add_source_leg_facts(delay_sources, legs, [group_column])
    on_itself = with_group[with_group["legs_back"] == 0]
    on_later_flights = with_group[with_group["legs_back"] > 0]

    arrived_in_chain = legs[legs["chain_id"].notna() & legs["ArrDelay"].notna()]

    summary = pd.DataFrame(
        {
            "flights": arrived_in_chain.groupby(group_column).size(),
            "flights_starting_delay": on_itself.groupby(group_column).size(),
            "new_delay_minutes": on_itself.groupby(group_column)["minutes"].sum(),
            "later_flights_delayed": on_later_flights.groupby(group_column).size(),
            "passed_on_minutes": on_later_flights.groupby(group_column)["minutes"].sum(),
        }
    )
    summary = summary.fillna(0)
    for count_column in ["flights", "flights_starting_delay", "later_flights_delayed"]:
        summary[count_column] = summary[count_column].astype("int64")

    # Left empty where no new delay appeared, so there is nothing to
    # divide by.
    summary["passed_on_per_new_minute"] = (
        summary["passed_on_minutes"] / summary["new_delay_minutes"]
    ).where(summary["new_delay_minutes"] > 0)

    summary.index.name = group_column
    return summary.reset_index()
