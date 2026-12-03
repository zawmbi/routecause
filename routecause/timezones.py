"""Convert airport local clock times to UTC and back.

The conversion is date-aware: it uses IANA zone names such as
"America/Chicago", so daylight saving changes are applied on the right
dates. A fixed UTC offset per airport would be wrong for part of the year.
"""

import numpy as np
import pandas as pd


def load_airport_timezones(csv_path):
    """Read the zone table into a dictionary keyed by BTS AirportSeqID.

    The key is the sequence ID, not the three-letter code, because BTS
    reuses codes and renames airports. Palm Beach is PBI in early 2026
    and DJT from August 2026.
    """
    table = pd.read_csv(csv_path)
    zone_by_airport_seq_id = {}
    for airport_seq_id, zone_name in zip(table["airport_seq_id"], table["timezone"]):
        zone_by_airport_seq_id[int(airport_seq_id)] = zone_name
    return zone_by_airport_seq_id


def find_airports_without_zone(flights, zone_by_airport_seq_id):
    """List airports in the data that the zone table does not cover."""
    origins = flights[["OriginAirportSeqID", "Origin"]].drop_duplicates()
    origins.columns = ["airport_seq_id", "airport"]
    destinations = flights[["DestAirportSeqID", "Dest"]].drop_duplicates()
    destinations.columns = ["airport_seq_id", "airport"]
    airports_in_data = pd.concat([origins, destinations]).drop_duplicates()

    missing = []
    for airport_seq_id, airport_code in zip(
        airports_in_data["airport_seq_id"], airports_in_data["airport"]
    ):
        if int(airport_seq_id) not in zone_by_airport_seq_id:
            missing.append(f"{airport_code} ({int(airport_seq_id)})")
    return sorted(missing)


def local_to_utc(local_times, zone_names):
    """Convert naive local timestamps to UTC, one time zone at a time.

    Each zone is handled separately because each has its own daylight
    saving rules.
    """
    pieces = []
    for zone_name in zone_names.dropna().unique():
        local_in_zone = local_times[zone_names == zone_name]
        localized = local_in_zone.dt.tz_localize(
            zone_name,
            # A clock time inside the spring-forward gap does not exist.
            # Move it to the first minute that does.
            nonexistent="shift_forward",
            # An autumn clock time that happens twice is read as the first
            # (daylight time) occurrence. BTS gives no way to tell which.
            ambiguous=np.ones(len(local_in_zone), dtype=bool),
        )
        pieces.append(localized.dt.tz_convert("UTC"))

    if len(pieces) == 0:
        return pd.Series(pd.NaT, index=local_times.index, dtype="datetime64[ns, UTC]")

    utc_times = pd.concat(pieces)
    # Rows with no zone are absent from the pieces and come back as NaT.
    return utc_times.reindex(local_times.index)


def utc_to_local_text(utc_times, zone_names, text_format="%Y-%m-%d %H:%M"):
    """Format UTC timestamps as local clock text at each row's airport."""
    pieces = []
    for zone_name in zone_names.dropna().unique():
        utc_in_zone = utc_times[zone_names == zone_name]
        local_in_zone = utc_in_zone.dt.tz_convert(zone_name)
        pieces.append(local_in_zone.dt.strftime(text_format))

    if len(pieces) == 0:
        return pd.Series(pd.NA, index=utc_times.index, dtype="string")

    local_text = pd.concat(pieces)
    return local_text.reindex(utc_times.index).astype("string")
