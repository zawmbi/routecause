"""Split a tail value that two aircraft are flying under.

In March 2026 ten Alaska tail values each showed two aircraft in the air
at once: one flying only between the Hawaiian islands, the other flying
the mainland and across to Hawaii. Leaving those tail values out lost
about 3,200 flights from the chains.

This step follows each aircraft from airport to airport and gives every
flight an aircraft_id. For an ordinary tail value the aircraft_id is the
tail value itself. For a split tail value it is the tail value plus
"_A" or "_B". Chains are then built per aircraft_id.

Two limits are kept visible instead of hidden:
  - When both aircraft are on the ground at the same airport, the data
    cannot say which one flew the next leg out. Those legs are flagged
    aircraft_uncertain, and the chain builder starts a new chain there.
  - A tail value that still shows simultaneous flights after the split
    (three aircraft, or bad records) stays excluded, as before.

One limit cannot be made visible. If an aircraft turns up, with no
record of the flight in, at an airport where the other aircraft is
recorded, its next leg is taken for the other aircraft's.
"""

import pandas as pd

from routecause.airports import miles_between
from routecause.tails import (
    SIMULTANEOUS_OVERLAP_THRESHOLD,
    TAIL_OK,
    TAIL_SIMULTANEOUS,
    TAIL_SPLIT,
    count_air_overlaps,
)

AIRCRAFT_LETTERS = ["A", "B"]


def new_aircraft(airport, place, seen_at, leg_minutes):
    """An aircraft first seen on the ground at this airport at this time."""
    return {
        # AirportID where the aircraft last landed, its (latitude,
        # longitude), and when it landed.
        "airport": airport,
        "place": place,
        "landed_at": seen_at,
        # Scheduled length of the last leg it flew.
        "last_leg_minutes": leg_minutes,
        # Set when the other aircraft was on the ground at the same
        # airport, so it is not known which one leaves on which leg.
        "unsure_at": None,
    }


def closest_in_leg_length(aircraft_list, positions, leg_minutes):
    """Of these aircraft, the one whose last leg was most like this leg.

    Used only when both aircraft are on the ground at the leg's origin.
    Two aircraft sharing a tail value do different kinds of flying (in
    March 2026, 40-minute island hops against flights of several hours),
    so the length of the last leg is the best evidence left.
    """
    chosen = positions[0]
    smallest_gap = abs(aircraft_list[chosen]["last_leg_minutes"] - leg_minutes)
    for position in positions:
        gap = abs(aircraft_list[position]["last_leg_minutes"] - leg_minutes)
        if gap < smallest_gap:
            chosen = position
            smallest_gap = gap
    return chosen


def pick_aircraft_at_airport(aircraft_list, origin, departure, leg_minutes):
    """Find the aircraft that the records place at the leg's origin.

    Returns the chosen position in aircraft_list (None if no aircraft is
    recorded there) and the positions of every aircraft that was on the
    ground there at departure time.
    """
    recorded_here = []
    on_ground_here = []
    for position, aircraft in enumerate(aircraft_list):
        if aircraft["airport"] != origin:
            continue
        recorded_here.append(position)
        if aircraft["landed_at"] <= departure:
            on_ground_here.append(position)

    if len(on_ground_here) > 0:
        # With more than one here this is a guess. The caller flags it.
        chosen = closest_in_leg_length(aircraft_list, on_ground_here, leg_minutes)
        return chosen, on_ground_here

    if len(recorded_here) > 0:
        # Headed here but not yet landed by the recorded times. The
        # airport still matches, so keep the aircraft. The chain builder
        # labels the impossible timing.
        return recorded_here[0], on_ground_here

    return None, on_ground_here


def pick_aircraft_that_moved(aircraft_list, origin_place, departure):
    """No aircraft is recorded at the origin, so one moved with no record.

    An aircraft in the air cannot be the one. If that leaves a choice,
    take the nearest: the shorter unrecorded move is the likelier one.
    """
    on_ground = []
    for position, aircraft in enumerate(aircraft_list):
        if aircraft["landed_at"] <= departure:
            on_ground.append(position)
    if len(on_ground) == 0:
        on_ground = list(range(len(aircraft_list)))

    chosen = on_ground[0]
    shortest_move = miles_between(aircraft_list[chosen]["place"], origin_place)
    for position in on_ground:
        move = miles_between(aircraft_list[position]["place"], origin_place)
        if move < shortest_move:
            chosen = position
            shortest_move = move
    return chosen


def time_leg_happened(legs):
    """Actual departure time. A cancelled leg has none, so its scheduled
    departure stands in."""
    return legs["actual_dep_utc"].fillna(legs["sched_dep_utc"])


def follow_two_aircraft(tail_legs, coordinates_by_airport_seq_id):
    """Say which of two aircraft flew each leg of one tail value.

    tail_legs must be in the order the legs happened (see
    time_leg_happened). Returns two lists with one entry per leg: the
    aircraft's position (0 or 1), and whether the choice was uncertain.
    """
    # The few facts needed about each leg, under short names.
    steps = pd.DataFrame(
        {
            "origin": tail_legs["OriginAirportID"],
            "origin_seq_id": tail_legs["OriginAirportSeqID"],
            "dest": tail_legs["DestAirportID"],
            "dest_seq_id": tail_legs["DestAirportSeqID"],
            "cancelled": tail_legs["Cancelled"],
            "departure": time_leg_happened(tail_legs),
            # A diverted leg has no arrival time, so the scheduled one
            # stands in.
            "arrival": tail_legs["actual_arr_utc"].fillna(tail_legs["sched_arr_utc"]),
            "minutes": tail_legs["CRSElapsedTime"],
        }
    )

    aircraft_list = []
    chosen_positions = []
    uncertain_flags = []

    for leg in steps.itertuples(index=False):
        origin_place = coordinates_by_airport_seq_id[int(leg.origin_seq_id)]
        chosen, on_ground_here = pick_aircraft_at_airport(
            aircraft_list, leg.origin, leg.departure, leg.minutes
        )
        if chosen is None and len(aircraft_list) < len(AIRCRAFT_LETTERS):
            aircraft_list.append(
                new_aircraft(leg.origin, origin_place, leg.departure, leg.minutes)
            )
            chosen = len(aircraft_list) - 1
        elif chosen is None:
            chosen = pick_aircraft_that_moved(
                aircraft_list, origin_place, leg.departure
            )
        chosen_positions.append(chosen)

        if leg.cancelled:
            # A cancelled leg never left, so no aircraft moves.
            uncertain_flags.append(False)
            continue

        if len(on_ground_here) > 1:
            for position in on_ground_here:
                aircraft_list[position]["unsure_at"] = leg.origin

        aircraft = aircraft_list[chosen]
        uncertain_flags.append(aircraft["unsure_at"] == leg.origin)
        aircraft["unsure_at"] = None
        # A diverted leg is assumed to end at its planned destination.
        # If it did not, the next leg is handled as an unrecorded move.
        aircraft["airport"] = leg.dest
        aircraft["place"] = coordinates_by_airport_seq_id[int(leg.dest_seq_id)]
        aircraft["landed_at"] = leg.arrival
        aircraft["last_leg_minutes"] = leg.minutes

    return chosen_positions, uncertain_flags


def split_shared_tails(
    flights,
    coordinates_by_airport_seq_id,
    overlap_threshold=SIMULTANEOUS_OVERLAP_THRESHOLD,
):
    """Add aircraft_id and aircraft_uncertain to every flight.

    Tail values labelled simultaneous_flights are split into two
    aircraft. Where the split leaves no simultaneous flights, the tail
    value's flights are relabelled so they are used in chains.
    """
    flights = flights.copy()

    aircraft_id = pd.Series(pd.NA, index=flights.index, dtype="string")
    is_ok = flights["tail_status"] == TAIL_OK
    aircraft_id[is_ok] = flights.loc[is_ok, "Tail_Number"]
    uncertain = pd.Series(False, index=flights.index)

    # Follow the aircraft in the order things actually happened. The
    # chain builder orders legs by schedule instead, which is right for
    # reading delays but would put a badly delayed leg in the wrong
    # place here, with the aircraft seeming to be somewhere it is not.
    shared = flights[flights["tail_status"] == TAIL_SIMULTANEOUS].copy()
    shared["happened_at"] = time_leg_happened(shared)
    shared = shared.sort_values(
        [
            "Tail_Number",
            "happened_at",
            "sched_dep_utc",
            "Flight_Number_Reporting_Airline",
        ],
        kind="stable",
    )
    for tail_value, tail_legs in shared.groupby("Tail_Number", sort=False):
        chosen_positions, uncertain_flags = follow_two_aircraft(
            tail_legs, coordinates_by_airport_seq_id
        )
        split_ids = []
        for position in chosen_positions:
            split_ids.append(tail_value + "_" + AIRCRAFT_LETTERS[position])
        aircraft_id[tail_legs.index] = split_ids
        uncertain[tail_legs.index] = uncertain_flags

    flights["aircraft_id"] = aircraft_id
    flights["aircraft_uncertain"] = uncertain

    # Check the result the same way the problem was found: count legs
    # that take off before the same aircraft's earlier leg has landed.
    was_split = flights["tail_status"] == TAIL_SIMULTANEOUS
    overlaps_by_aircraft = count_air_overlaps(flights[was_split], "aircraft_id")
    still_simultaneous = overlaps_by_aircraft[overlaps_by_aircraft >= overlap_threshold]
    tails_still_simultaneous = flights.loc[
        flights["aircraft_id"].isin(still_simultaneous.index), "Tail_Number"
    ].unique()
    split_failed = was_split & flights["Tail_Number"].isin(tails_still_simultaneous)
    split_worked = was_split & ~split_failed

    flights.loc[split_worked, "tail_status"] = TAIL_SPLIT
    flights.loc[split_failed, "aircraft_id"] = pd.NA
    flights.loc[split_failed, "aircraft_uncertain"] = False
    return flights


def summarize_split_tails(flights):
    """One row per aircraft that came out of a split tail value."""
    split = flights[flights["tail_status"] == TAIL_SPLIT]
    overlaps_by_aircraft = count_air_overlaps(split, "aircraft_id")

    rows = []
    for aircraft_id, group in split.groupby("aircraft_id"):
        rows.append(
            {
                "aircraft_id": aircraft_id,
                "flights": len(group),
                "airports": group["Origin"].nunique(),
                "median_leg_minutes": float(group["CRSElapsedTime"].median()),
                "uncertain_legs": int(group["aircraft_uncertain"].sum()),
                "overlaps_left": int(overlaps_by_aircraft.get(aircraft_id, 0)),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "aircraft_id",
            "flights",
            "airports",
            "median_leg_minutes",
            "uncertain_legs",
            "overlaps_left",
        ],
    )
