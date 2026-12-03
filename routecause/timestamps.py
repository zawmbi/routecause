"""Build UTC scheduled and actual timestamps for every flight."""

import pandas as pd

from routecause.timezones import local_to_utc


def hhmm_to_minutes(hhmm_text):
    """Turn hhmm text into minutes after midnight.

    "0930" becomes 570. "2400" becomes 1440, which is midnight at the END
    of the day, so adding it to the date lands on the next calendar day.
    """
    hhmm_number = pd.to_numeric(hhmm_text, errors="coerce")
    hours = hhmm_number // 100
    minutes = hhmm_number % 100
    return hours * 60 + minutes


def minutes_to_timedelta(minutes):
    return pd.to_timedelta(minutes, unit="m")


def add_utc_timestamps(flights, zone_by_airport_seq_id):
    """Add scheduled and actual departure and arrival times in UTC.

    Only ONE clock time is read from the file: the scheduled departure.
    Everything else is built by adding minutes to it:

        scheduled arrival = scheduled departure + CRSElapsedTime
        actual departure  = scheduled departure + DepDelay
        actual arrival    = scheduled arrival   + ArrDelay

    FlightDate is the scheduled departure date, so reading the actual
    clock times directly would put after-midnight departures and arrivals
    on the wrong day. Adding minutes cannot make that mistake.
    """
    flights = flights.copy()

    origin_zone = flights["OriginAirportSeqID"].map(zone_by_airport_seq_id)
    dest_zone = flights["DestAirportSeqID"].map(zone_by_airport_seq_id)
    flights["origin_tz"] = origin_zone.astype("string")
    flights["dest_tz"] = dest_zone.astype("string")

    flight_date = pd.to_datetime(flights["FlightDate"])
    scheduled_minutes = hhmm_to_minutes(flights["CRSDepTime"])
    local_scheduled_departure = flight_date + minutes_to_timedelta(scheduled_minutes)

    flights["sched_dep_utc"] = local_to_utc(
        local_scheduled_departure, flights["origin_tz"]
    )
    flights["sched_arr_utc"] = flights["sched_dep_utc"] + minutes_to_timedelta(
        flights["CRSElapsedTime"]
    )

    # Cancelled flights have no DepDelay, so their actual times stay empty.
    # Diverted flights have a DepDelay but no ArrDelay.
    flights["actual_dep_utc"] = flights["sched_dep_utc"] + minutes_to_timedelta(
        flights["DepDelay"]
    )
    flights["actual_arr_utc"] = flights["sched_arr_utc"] + minutes_to_timedelta(
        flights["ArrDelay"]
    )
    return flights
