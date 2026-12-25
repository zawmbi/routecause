"""Rebuild each aircraft's day as chains of consecutive legs.

A chain is a run of legs flown by one aircraft where each leg starts at
the airport the previous leg ended at. The aircraft is identified by
aircraft_id: the tail value, or one half of a tail value that two
aircraft share (see shared_tails.py). Chains are built across ALL
carriers, because regional partners report under their own codes. Filter
by carrier only after this step.
"""

import numpy as np
import pandas as pd

from routecause.tails import TAIL_STATUSES_IN_CHAINS

MAX_GROUND_GAP_MINUTES = 8 * 60
MINIMUM_TURN_PERCENTILE = 0.05
# Below this many observed turns, a carrier-and-airport percentile is too
# noisy, so the carrier-wide value is used instead.
MINIMUM_TURN_SAMPLE_SIZE = 30

BREAK_FIRST_LEG = "first_leg_in_data"
BREAK_THIS_CANCELLED = "this_leg_cancelled"
BREAK_PREVIOUS_CANCELLED = "previous_leg_cancelled"
BREAK_PREVIOUS_DIVERTED = "previous_leg_diverted"
BREAK_AIRPORT_MISMATCH = "airport_mismatch"
BREAK_OVERLAP = "overlap"
BREAK_SCHEDULED_BEFORE_ARRIVAL = "scheduled_before_previous_arrival"
BREAK_LONG_GROUND_GAP = "long_ground_gap"
BREAK_AIRCRAFT_UNCERTAIN = "aircraft_uncertain"
NO_BREAK = "linked"

CHAIN_COLUMNS = [
    "prev_dest",
    "prev_arr_delay",
    "break_reason",
    "is_chain_start",
    "chain_id",
    "leg_seq",
    "is_first_departure_of_day",
    "sched_turn_minutes",
    "actual_turn_minutes",
    "min_turn_minutes",
    "min_turn_basis",
    "slack_minutes",
    "propagated_delay",
    "new_delay",
    "ground_absorbed",
    "air_absorbed",
]


def minutes_between(later_times, earlier_times):
    return (later_times - earlier_times).dt.total_seconds() / 60


def sort_legs_by_tail_and_schedule(legs):
    """Order each aircraft's legs by SCHEDULED departure.

    Scheduled order is used because cancelled legs have no actual times.
    The extra sort keys only make ties come out the same way every run.
    """
    return legs.sort_values(
        [
            "aircraft_id",
            "sched_dep_utc",
            "sched_arr_utc",
            "Flight_Number_Reporting_Airline",
        ],
        kind="stable",
    )


def add_previous_leg_columns(legs):
    """Copy facts about the previous leg of the same aircraft onto each row."""
    by_tail = legs.groupby("aircraft_id", sort=False)
    legs["prev_dest"] = by_tail["Dest"].shift(1)
    legs["prev_dest_airport_id"] = by_tail["DestAirportID"].shift(1)
    legs["prev_cancelled"] = by_tail["Cancelled"].shift(1)
    legs["prev_diverted"] = by_tail["Diverted"].shift(1)
    legs["prev_arr_delay"] = by_tail["ArrDelay"].shift(1)
    legs["prev_sched_arr_utc"] = by_tail["sched_arr_utc"].shift(1)
    legs["prev_actual_arr_utc"] = by_tail["actual_arr_utc"].shift(1)
    legs["has_previous_leg"] = by_tail.cumcount() > 0
    return legs


def as_plain_bool(series):
    """Missing values count as False so they can be used as conditions."""
    return series.fillna(False).astype(bool).to_numpy()


def label_chain_breaks(legs, max_ground_gap_minutes):
    """Decide, for each leg, whether it continues the chain or starts one.

    The first rule that applies gives the reason. Every break is kept as a
    visible label, so a reader can see where the aircraft's history could
    not be followed.
    """
    legs["sched_turn_minutes"] = minutes_between(
        legs["sched_dep_utc"], legs["prev_sched_arr_utc"]
    )
    legs["actual_turn_minutes"] = minutes_between(
        legs["actual_dep_utc"], legs["prev_actual_arr_utc"]
    )

    is_first_leg = ~legs["has_previous_leg"].to_numpy()
    this_cancelled = legs["Cancelled"].to_numpy()
    previous_cancelled = as_plain_bool(legs["prev_cancelled"])
    previous_diverted = as_plain_bool(legs["prev_diverted"])
    # The aircraft is not where the previous reported leg left it. This
    # happens with unreported legs (ferry, international) and bad records.
    # Compared by AirportID because an airport code can change.
    airport_mismatch = as_plain_bool(
        legs["prev_dest_airport_id"] != legs["OriginAirportID"]
    )
    # The actual times say this leg left before the previous one arrived.
    # One aircraft cannot do that, so the two records do not belong
    # together in this order.
    overlap = as_plain_bool(legs["actual_turn_minutes"] < 0)
    # This leg was SCHEDULED to leave before the previous leg was
    # scheduled to arrive, yet the actual times are possible. The
    # aircraft was not the one the schedule was built around, so this
    # leg's delay cannot be read as inherited from this aircraft.
    scheduled_before_arrival = as_plain_bool(legs["sched_turn_minutes"] < 0)
    long_ground_gap = as_plain_bool(
        legs["sched_turn_minutes"] > max_ground_gap_minutes
    )
    # Two aircraft sharing this tail value were on the ground at this
    # airport together, so the previous leg may belong to the other one.
    # Listed last: it only labels legs that would otherwise be linked.
    aircraft_uncertain = as_plain_bool(legs["aircraft_uncertain"])

    conditions = [
        is_first_leg,
        this_cancelled,
        previous_cancelled,
        previous_diverted,
        airport_mismatch,
        overlap,
        scheduled_before_arrival,
        long_ground_gap,
        aircraft_uncertain,
    ]
    reasons = [
        BREAK_FIRST_LEG,
        BREAK_THIS_CANCELLED,
        BREAK_PREVIOUS_CANCELLED,
        BREAK_PREVIOUS_DIVERTED,
        BREAK_AIRPORT_MISMATCH,
        BREAK_OVERLAP,
        BREAK_SCHEDULED_BEFORE_ARRIVAL,
        BREAK_LONG_GROUND_GAP,
        BREAK_AIRCRAFT_UNCERTAIN,
    ]
    break_reason = np.select(conditions, reasons, default=NO_BREAK)
    legs["break_reason"] = pd.Series(break_reason, index=legs.index, dtype="string")
    legs["is_chain_start"] = legs["break_reason"] != NO_BREAK

    # Turn times and the previous arrival delay only mean something when
    # the previous leg is linked to this one.
    not_linked = legs["is_chain_start"]
    legs.loc[not_linked, "sched_turn_minutes"] = np.nan
    legs.loc[not_linked, "actual_turn_minutes"] = np.nan
    legs.loc[not_linked, "prev_arr_delay"] = np.nan
    return legs


def add_chain_ids(legs):
    """Number the chains within each aircraft and the legs within each chain."""
    chain_number = legs.groupby("aircraft_id", sort=False)["is_chain_start"].cumsum()
    chain_number_text = chain_number.astype("int64").astype("string").str.zfill(3)
    legs["chain_id"] = legs["aircraft_id"] + "-" + chain_number_text
    legs["leg_seq"] = legs.groupby("chain_id", sort=False).cumcount() + 1
    return legs


def add_first_departure_of_day(legs):
    """Mark each aircraft's first operated departure of each FlightDate.

    FlightDate is the local scheduled departure date. Cancelled legs never
    departed, so they cannot be the first departure.
    """
    operated = legs[~legs["Cancelled"]]
    position_in_day = operated.groupby(
        ["aircraft_id", "FlightDate"], sort=False
    ).cumcount()
    is_first = pd.Series(False, index=legs.index)
    is_first.loc[operated.index] = (position_in_day == 0).to_numpy()
    legs["is_first_departure_of_day"] = is_first
    return legs


def compute_minimum_turns(legs):
    """Minimum turn = a low percentile of observed actual turns.

    Computed per carrier and airport, from linked legs only. Returns one
    table per level so the caller can fall back to the carrier-wide value
    where an airport has few observations.
    """
    linked = legs[(~legs["is_chain_start"]) & legs["actual_turn_minutes"].notna()]

    by_carrier_airport = linked.groupby(["Reporting_Airline", "Origin"])[
        "actual_turn_minutes"
    ]
    carrier_airport_table = pd.DataFrame(
        {
            "min_turn_carrier_airport": by_carrier_airport.quantile(
                MINIMUM_TURN_PERCENTILE
            ),
            "turns_observed": by_carrier_airport.size(),
        }
    ).reset_index()

    by_carrier = linked.groupby("Reporting_Airline")["actual_turn_minutes"]
    carrier_table = pd.DataFrame(
        {
            "min_turn_carrier": by_carrier.quantile(MINIMUM_TURN_PERCENTILE),
            "carrier_turns_observed": by_carrier.size(),
        }
    ).reset_index()

    return carrier_airport_table, carrier_table


def add_minimum_turn(legs, carrier_airport_table, carrier_table):
    """Attach the minimum turn that applies to each leg's carrier and origin."""
    row_labels = legs.index
    legs = legs.merge(
        carrier_airport_table, on=["Reporting_Airline", "Origin"], how="left"
    )
    legs = legs.merge(carrier_table, on="Reporting_Airline", how="left")
    legs.index = row_labels

    enough_observations = legs["turns_observed"] >= MINIMUM_TURN_SAMPLE_SIZE
    legs["min_turn_minutes"] = legs["min_turn_carrier_airport"].where(
        enough_observations, legs["min_turn_carrier"]
    )
    basis = pd.Series("carrier", index=legs.index, dtype="string")
    basis[enough_observations.to_numpy()] = "carrier_airport"
    basis[legs["min_turn_minutes"].isna().to_numpy()] = pd.NA
    legs["min_turn_basis"] = basis

    legs = legs.drop(
        columns=[
            "min_turn_carrier_airport",
            "turns_observed",
            "min_turn_carrier",
            "carrier_turns_observed",
        ]
    )
    return legs


def propagated_delay_minutes(dep_delay, prev_arr_delay, slack_minutes):
    """Delay this leg inherited from the previous leg.

        propagated = max(0, min(DepDelay, previous ArrDelay - slack))

    The inbound delay is first reduced by the slack in the schedule. It
    can never be more than this leg's own departure delay, and never
    below zero.
    """
    # Negative slack means the scheduled turn is shorter than the
    # minimum turn. Treat that as no slack, so a leg cannot inherit more
    # delay than the inbound aircraft actually had.
    usable_slack = slack_minutes.clip(lower=0)
    inbound_delay_after_slack = prev_arr_delay - usable_slack
    smaller_of_the_two = np.minimum(dep_delay, inbound_delay_after_slack)
    return smaller_of_the_two.clip(lower=0)


def add_delay_breakdown(legs):
    """Split each leg's arrival delay into inherited and new minutes."""
    legs["slack_minutes"] = legs["sched_turn_minutes"] - legs["min_turn_minutes"]

    propagated = propagated_delay_minutes(
        legs["DepDelay"], legs["prev_arr_delay"], legs["slack_minutes"]
    )
    # A chain start has no linked previous leg, so nothing is counted as
    # inherited. All of its arrival delay is counted as appearing here.
    departed_chain_start = legs["is_chain_start"] & legs["DepDelay"].notna()
    propagated = propagated.where(~departed_chain_start, 0.0)
    legs["propagated_delay"] = propagated

    legs["new_delay"] = legs["ArrDelay"] - legs["propagated_delay"]

    # Positive numbers mean delay was made up. Negative means it grew.
    legs["ground_absorbed"] = legs["prev_arr_delay"] - legs["DepDelay"]
    legs["air_absorbed"] = legs["DepDelay"] - legs["ArrDelay"]
    return legs


def build_chains(flights, max_ground_gap_minutes=MAX_GROUND_GAP_MINUTES):
    """Add chain columns to the flights table.

    Flights with no usable aircraft_id (blank tail values, and shared
    tail values that could not be split) keep empty chain columns. They
    stay in the table for the metrics.
    """
    legs = flights[flights["tail_status"].isin(TAIL_STATUSES_IN_CHAINS)].copy()
    legs = sort_legs_by_tail_and_schedule(legs)
    legs = add_previous_leg_columns(legs)
    legs = label_chain_breaks(legs, max_ground_gap_minutes)
    legs = add_chain_ids(legs)
    legs = add_first_departure_of_day(legs)

    carrier_airport_table, carrier_table = compute_minimum_turns(legs)
    legs = add_minimum_turn(legs, carrier_airport_table, carrier_table)
    legs = add_delay_breakdown(legs)

    result = flights.join(legs[CHAIN_COLUMNS])
    # Flights outside chains have no leg number. A nullable integer type
    # keeps the numbers whole and still allows empty values.
    result["leg_seq"] = result["leg_seq"].astype("Int64")
    return result, carrier_airport_table, carrier_table
