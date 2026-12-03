"""Handle the five airline-reported delay cause fields.

Facts about these fields that the rest of the project relies on:
  - They are only filled when the ARRIVAL delay is 15 minutes or more.
  - They add up to the arrival delay, not the departure delay.
  - They are categories chosen by the reporting airline.
"""

import numpy as np
import pandas as pd

CAUSE_COLUMNS = [
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

CAUSE_REPORTED = "reported"
CAUSE_NOT_REPORTED = "not reported"

CAUSE_REPORTING_THRESHOLD_MINUTES = 15

# Display names. WeatherDelay is labelled "extreme weather" on purpose:
# airlines code most ordinary bad weather under NASDelay, so the
# WeatherDelay field must never be presented as the weather share.
CAUSE_LABELS = {
    "CarrierDelay": "Air carrier (airline-reported category)",
    "WeatherDelay": "Extreme weather (airline-reported category)",
    "NASDelay": "National aviation system (airline-reported category, includes non-extreme weather)",
    "SecurityDelay": "Security (airline-reported category)",
    "LateAircraftDelay": "Late-arriving aircraft (airline-reported category)",
}


def add_cause_status(flights):
    """Label each flight "reported" or "not reported" for delay causes.

    When causes are not reported the five fields are left EMPTY. Filling
    them with zero would claim "zero minutes of carrier delay", which the
    data does not say.
    """
    flights = flights.copy()

    delay_meets_threshold = flights["ArrDelay"] >= CAUSE_REPORTING_THRESHOLD_MINUTES
    all_causes_present = flights[CAUSE_COLUMNS].notna().all(axis=1)
    is_reported = delay_meets_threshold & all_causes_present

    for column_name in CAUSE_COLUMNS:
        flights[column_name] = flights[column_name].where(is_reported, np.nan)

    status = pd.Series(CAUSE_NOT_REPORTED, index=flights.index, dtype="string")
    status[is_reported] = CAUSE_REPORTED
    flights["cause_status"] = status
    return flights


def total_cause_minutes(flights):
    """Sum of the five cause fields. Empty when causes are not reported."""
    total = flights[CAUSE_COLUMNS].sum(axis=1, min_count=len(CAUSE_COLUMNS))
    return total


def share_of_causes_matching_arrival_delay(flights):
    """Among flights with reported causes, how often the five fields add up
    exactly to ArrDelay. Returns the share and the number of flights."""
    reported = flights[flights["cause_status"] == CAUSE_REPORTED]
    if len(reported) == 0:
        return {"share": None, "flights": 0}
    matches = total_cause_minutes(reported) == reported["ArrDelay"]
    return {"share": float(matches.mean()), "flights": len(reported)}


def describe_reported_causes(flight_row):
    """List the cause categories with minutes above zero for one flight."""
    if flight_row["cause_status"] != CAUSE_REPORTED:
        return CAUSE_NOT_REPORTED
    parts = []
    for column_name in CAUSE_COLUMNS:
        minutes = flight_row[column_name]
        if minutes > 0:
            parts.append(f"{column_name} {int(minutes)}")
    return ", ".join(parts)
