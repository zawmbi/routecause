"""Airport coordinates and the distance between two airports."""

import math

import pandas as pd

EARTH_RADIUS_MILES = 3958.8


def load_airport_coordinates(csv_path):
    """Read (latitude, longitude) into a dictionary keyed by BTS AirportSeqID.

    Reads the same reference table as the time zones, which was built
    only from airports that have coordinates.
    """
    table = pd.read_csv(csv_path)
    coordinates_by_airport_seq_id = {}
    for airport_seq_id, latitude, longitude in zip(
        table["airport_seq_id"], table["latitude"], table["longitude"]
    ):
        coordinates_by_airport_seq_id[int(airport_seq_id)] = (
            float(latitude),
            float(longitude),
        )
    return coordinates_by_airport_seq_id


def miles_between(place_a, place_b):
    """Great-circle distance between two (latitude, longitude) pairs."""
    latitude_a = math.radians(place_a[0])
    latitude_b = math.radians(place_b[0])
    latitude_change = latitude_b - latitude_a
    longitude_change = math.radians(place_b[1] - place_a[1])

    # The haversine formula.
    half_chord_squared = (
        math.sin(latitude_change / 2) ** 2
        + math.cos(latitude_a) * math.cos(latitude_b) * math.sin(longitude_change / 2) ** 2
    )
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(half_chord_squared))
