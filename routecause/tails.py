"""Decide which tail values can be used to rebuild an aircraft's day.

No row is deleted here. Each flight gets a tail_status. Flights with
status "ok" are used for chains, and so are flights whose shared tail
value was split into two aircraft (see shared_tails.py). Every flight
stays in the table so completion factor and cancellation counts remain
complete.
"""

import pandas as pd

TAIL_OK = "ok"
TAIL_BLANK = "blank"
TAIL_SIMULTANEOUS = "simultaneous_flights"
TAIL_SPLIT = "split_into_two_aircraft"

# Statuses whose flights have an aircraft_id and go into chains.
TAIL_STATUSES_IN_CHAINS = [TAIL_OK, TAIL_SPLIT]

# A tail value with this many in-the-air overlaps in one month is treated
# as covering more than one aircraft. In March 2026 the values fell into
# two clear groups: ten values with 60 to 161 overlaps each, and every
# other value with 3 or fewer.
SIMULTANEOUS_OVERLAP_THRESHOLD = 10


def clean_tail_numbers(flights):
    """Trim spaces and uppercase tail values. A missing tail becomes ""."""
    flights = flights.copy()
    cleaned = flights["Tail_Number"].fillna("")
    cleaned = cleaned.str.strip()
    cleaned = cleaned.str.upper()
    flights["Tail_Number"] = cleaned
    return flights


def count_air_overlaps(flights, id_column):
    """Count, per aircraft, legs that take off before an earlier leg lands.

    id_column names the column that identifies the aircraft: Tail_Number
    before shared tail values are split, aircraft_id after.

    Wheels-off is actual departure plus taxi-out. Wheels-on is actual
    arrival minus taxi-in. Legs missing either time (cancelled, diverted)
    are left out.
    """
    wheels_off = flights["actual_dep_utc"] + pd.to_timedelta(
        flights["TaxiOut"], unit="m"
    )
    wheels_on = flights["actual_arr_utc"] - pd.to_timedelta(
        flights["TaxiIn"], unit="m"
    )
    airborne = pd.DataFrame(
        {
            id_column: flights[id_column],
            "wheels_off": wheels_off,
            "wheels_on": wheels_on,
        }
    )
    airborne = airborne.dropna(subset=[id_column, "wheels_off", "wheels_on"])
    airborne = airborne[airborne[id_column] != ""]
    airborne = airborne.sort_values([id_column, "wheels_off"])

    # Latest landing seen on this aircraft before the current leg.
    latest_landing = airborne.groupby(id_column)["wheels_on"].cummax()
    earlier_latest_landing = latest_landing.groupby(airborne[id_column]).shift(1)

    is_overlap = airborne["wheels_off"] < earlier_latest_landing
    return airborne[is_overlap].groupby(id_column).size()


def count_air_overlaps_by_tail(flights):
    """In-the-air overlaps per reported tail value."""
    return count_air_overlaps(flights, "Tail_Number")


def add_tail_status(flights, overlap_threshold=SIMULTANEOUS_OVERLAP_THRESHOLD):
    """Label each flight's tail value as ok, blank or simultaneous_flights."""
    flights = flights.copy()

    overlaps_by_tail = count_air_overlaps_by_tail(flights)
    simultaneous_tails = overlaps_by_tail[overlaps_by_tail >= overlap_threshold].index

    status = pd.Series(TAIL_OK, index=flights.index, dtype="string")
    status[flights["Tail_Number"].isin(simultaneous_tails)] = TAIL_SIMULTANEOUS
    status[flights["Tail_Number"] == ""] = TAIL_BLANK
    flights["tail_status"] = status

    # Flag (do not drop) tail values whose every flight in the data was
    # cancelled. Cancelled legs already break chains.
    all_cancelled_by_tail = flights.groupby("Tail_Number")["Cancelled"].transform("all")
    flights["tail_only_cancelled"] = all_cancelled_by_tail & (
        flights["Tail_Number"] != ""
    )
    return flights


def summarize_tail_status(flights):
    """Count flights and distinct tail values in each status."""
    rows = []
    for status_name, group in flights.groupby("tail_status"):
        rows.append(
            {
                "tail_status": status_name,
                "flights": len(group),
                "cancelled_flights": int(group["Cancelled"].sum()),
                "distinct_tail_values": group["Tail_Number"].nunique(),
            }
        )
    return pd.DataFrame(rows)
