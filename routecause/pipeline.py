"""Run every cleaning and chain-building step in order."""

from routecause.causes import add_cause_status
from routecause.chains import build_chains
from routecause.shared_tails import split_shared_tails
from routecause.tails import (
    SIMULTANEOUS_OVERLAP_THRESHOLD,
    add_tail_status,
    clean_tail_numbers,
)
from routecause.timestamps import add_utc_timestamps
from routecause.timezones import find_airports_without_zone


def build_legs(
    raw_flights,
    zone_by_airport_seq_id,
    coordinates_by_airport_seq_id,
    overlap_threshold=SIMULTANEOUS_OVERLAP_THRESHOLD,
):
    """Turn loaded BTS rows into the legs table.

    Every input row comes out again. Rows that cannot be used in chains
    are labelled, not removed.
    """
    missing_airports = find_airports_without_zone(raw_flights, zone_by_airport_seq_id)
    if len(missing_airports) > 0:
        # Stop here. A flight with no time zone would get no timestamp
        # and would silently drop out of its aircraft's chain.
        raise ValueError(f"Airports with no time zone: {missing_airports}")

    flights = clean_tail_numbers(raw_flights)
    flights = add_utc_timestamps(flights, zone_by_airport_seq_id)
    flights = add_cause_status(flights)
    flights = add_tail_status(flights, overlap_threshold)
    flights = split_shared_tails(
        flights, coordinates_by_airport_seq_id, overlap_threshold
    )
    legs, carrier_airport_turns, carrier_turns = build_chains(flights)
    return legs, carrier_airport_turns, carrier_turns
