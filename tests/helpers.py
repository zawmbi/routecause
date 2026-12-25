"""Small hand-made flights for the tests.

Each test builds a few legs with make_leg, so the expected answer can be
worked out by hand.
"""

import numpy as np
import pandas as pd

from routecause.load import RAW_COLUMNS, TEXT_COLUMNS, clean_flag_columns
from routecause.pipeline import build_legs
from routecause.tails import SIMULTANEOUS_OVERLAP_THRESHOLD

ZONE_BY_CODE = {
    "ORD": "America/Chicago",
    "DEN": "America/Denver",
    "SFO": "America/Los_Angeles",
    "EWR": "America/New_York",
    "PHX": "America/Phoenix",
    # One airport under two codes, as when BTS renames an airport.
    "PBI": "America/New_York",
    "DJT": "America/New_York",
}

# Made-up AirportIDs for the tests. PBI and DJT share one ID on purpose.
AIRPORT_ID_BY_CODE = {
    "ORD": 100,
    "DEN": 200,
    "SFO": 300,
    "EWR": 400,
    "PHX": 500,
    "PBI": 600,
    "DJT": 600,
}

# The sequence ID changes when an airport is renamed, so the renamed
# airport gets a new one.
AIRPORT_SEQ_ID_BY_CODE = {
    "ORD": 10001,
    "DEN": 20001,
    "SFO": 30001,
    "EWR": 40001,
    "PHX": 50001,
    "PBI": 60001,
    "DJT": 60002,
}

# Real (latitude, longitude) of each airport.
COORDINATES_BY_CODE = {
    "ORD": (41.98, -87.90),
    "DEN": (39.86, -104.67),
    "SFO": (37.62, -122.37),
    "EWR": (40.69, -74.17),
    "PHX": (33.43, -112.01),
    "PBI": (26.68, -80.10),
    "DJT": (26.68, -80.10),
}

TEST_ZONES = {}
TEST_COORDINATES = {}
for airport_code, airport_seq_id in AIRPORT_SEQ_ID_BY_CODE.items():
    TEST_ZONES[airport_seq_id] = ZONE_BY_CODE[airport_code]
    TEST_COORDINATES[airport_seq_id] = COORDINATES_BY_CODE[airport_code]


def make_leg(
    tail,
    origin,
    dest,
    date,
    dep,
    elapsed=120,
    dep_delay=0,
    arr_delay=0,
    carrier="UA",
    flight_number="100",
    cancelled=False,
    diverted=False,
    causes=None,
):
    """One raw BTS-style row. Times are local hhmm text, like the file."""
    row = {}
    for column_name in RAW_COLUMNS:
        row[column_name] = np.nan

    row["FlightDate"] = date
    row["Reporting_Airline"] = carrier
    row["Tail_Number"] = tail
    row["Flight_Number_Reporting_Airline"] = flight_number
    row["Origin"] = origin
    row["Dest"] = dest
    row["OriginAirportID"] = AIRPORT_ID_BY_CODE[origin]
    row["OriginAirportSeqID"] = AIRPORT_SEQ_ID_BY_CODE[origin]
    row["DestAirportID"] = AIRPORT_ID_BY_CODE[dest]
    row["DestAirportSeqID"] = AIRPORT_SEQ_ID_BY_CODE[dest]
    row["CRSDepTime"] = dep
    row["CRSElapsedTime"] = elapsed
    row["Cancelled"] = 1.0 if cancelled else 0.0
    row["Diverted"] = 1.0 if diverted else 0.0

    if not cancelled:
        row["DepDelay"] = dep_delay
        row["TaxiOut"] = 10
    if not cancelled and not diverted:
        row["ArrDelay"] = arr_delay
        row["TaxiIn"] = 5
        row["ActualElapsedTime"] = elapsed + arr_delay - dep_delay
        row["AirTime"] = row["ActualElapsedTime"] - 15

    if causes is not None:
        for cause_column, minutes in causes.items():
            row[cause_column] = minutes
    return row


def make_raw_flights(rows):
    """A table shaped like the output of load_month."""
    flights = pd.DataFrame(rows, columns=RAW_COLUMNS)
    for column_name in TEXT_COLUMNS:
        flights[column_name] = flights[column_name].astype("string")
    return clean_flag_columns(flights)


def run_pipeline(rows, overlap_threshold=SIMULTANEOUS_OVERLAP_THRESHOLD):
    """Build the legs table from hand-made rows.

    A test about shared tail values passes a low overlap_threshold, so
    that a handful of legs is enough to count as simultaneous flights.
    """
    raw_flights = make_raw_flights(rows)
    legs, _, _ = build_legs(
        raw_flights, TEST_ZONES, TEST_COORDINATES, overlap_threshold
    )
    return legs


def utc(text):
    return pd.Timestamp(text, tz="UTC")
