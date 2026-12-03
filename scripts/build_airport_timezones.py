"""Build the airport time zone table from the BTS Master Coordinate table.

BTS gives each airport's coordinates but only a fixed UTC offset, which
cannot handle daylight saving time. This script looks up the IANA zone
name (for example "America/Chicago") from the coordinates.

The output has one row per AIRPORT_SEQ_ID, which is how BTS identifies an
airport at a point in time. The three-letter code is not a safe key: BTS
reuses codes for different airports and renames airports.

Usage:
    python scripts/build_airport_timezones.py <T_MASTER_CORD.csv> <output.csv>

Column names confirmed against the real file: AIRPORT_SEQ_ID, AIRPORT_ID,
AIRPORT, LATITUDE, LONGITUDE, UTC_LOCAL_TIME_VARIATION.
"""

import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from timezonefinder import TimezoneFinder

# A winter date, so the zone's offset is its standard-time offset. That is
# what BTS records in UTC_LOCAL_TIME_VARIATION.
WINTER_DATE = datetime(2026, 1, 15, 12, 0)


def load_airports(master_coordinate_path):
    airports = pd.read_csv(
        master_coordinate_path,
        usecols=[
            "AIRPORT_SEQ_ID",
            "AIRPORT_ID",
            "AIRPORT",
            "LATITUDE",
            "LONGITUDE",
            "UTC_LOCAL_TIME_VARIATION",
        ],
        dtype={"AIRPORT": "string", "UTC_LOCAL_TIME_VARIATION": "string"},
    )
    return airports


def find_zone_names(airports):
    finder = TimezoneFinder()
    zone_names = []
    for latitude, longitude in zip(airports["LATITUDE"], airports["LONGITUDE"]):
        zone_names.append(finder.timezone_at(lat=latitude, lng=longitude))
    return zone_names


def standard_offset_as_bts_text(zone_name):
    """The zone's winter UTC offset in the BTS style, e.g. '-0600'."""
    offset = WINTER_DATE.replace(tzinfo=ZoneInfo(zone_name)).utcoffset()
    total_minutes = int(offset.total_seconds() // 60)
    sign = "-" if total_minutes < 0 else "+"
    hours = abs(total_minutes) // 60
    minutes = abs(total_minutes) % 60
    return f"{sign}{hours:02d}{minutes:02d}"


def add_offset_check(airports):
    """Put each zone's standard offset beside the offset BTS recorded.

    The two come from different sources, so agreement is an independent
    check on the coordinate lookup.
    """
    zone_offsets = []
    for zone_name in airports["timezone"]:
        zone_offsets.append(standard_offset_as_bts_text(zone_name))
    airports["zone_standard_offset"] = pd.array(zone_offsets, dtype="string")

    # BTS writes "-600" for minus six hours. Pad it to "-0600" to compare.
    bts_offset = airports["UTC_LOCAL_TIME_VARIATION"].str.strip()
    bts_sign = bts_offset.str.slice(0, 1)
    bts_digits = bts_offset.str.slice(1).str.zfill(4)
    airports["bts_standard_offset"] = bts_sign + bts_digits
    return airports


def main():
    master_coordinate_path = sys.argv[1]
    output_path = sys.argv[2]

    airports = load_airports(master_coordinate_path)
    print("Rows in Master Coordinate table:", len(airports))
    print(
        "Duplicate AIRPORT_SEQ_ID values:",
        int(airports["AIRPORT_SEQ_ID"].duplicated().sum()),
    )

    has_coordinates = airports["LATITUDE"].notna() & airports["LONGITUDE"].notna()
    print("Rows with no coordinates (left out):", int((~has_coordinates).sum()))
    airports = airports[has_coordinates].copy()

    airports["timezone"] = pd.array(find_zone_names(airports), dtype="string")
    has_zone = airports["timezone"].notna()
    print("Rows with no zone found (left out):", int((~has_zone).sum()))
    airports = airports[has_zone].copy()

    airports = add_offset_check(airports)

    output = airports.rename(
        columns={
            "AIRPORT_SEQ_ID": "airport_seq_id",
            "AIRPORT_ID": "airport_id",
            "AIRPORT": "airport",
            "LATITUDE": "latitude",
            "LONGITUDE": "longitude",
        }
    )
    output = output[
        [
            "airport_seq_id",
            "airport_id",
            "airport",
            "timezone",
            "latitude",
            "longitude",
            "zone_standard_offset",
            "bts_standard_offset",
        ]
    ]
    output = output.sort_values("airport_seq_id")
    output.to_csv(output_path, index=False)
    print("Wrote", len(output), "rows to", output_path)


if __name__ == "__main__":
    main()
