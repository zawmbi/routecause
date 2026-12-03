"""Read one monthly BTS "Reporting Carrier On-Time Performance" CSV."""

import pandas as pd

# Column names confirmed against the March 2026 file header.
RAW_COLUMNS = [
    "FlightDate",
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    # Airport codes can change or be reused over the years. AirportID
    # identifies the airport itself. AirportSeqID identifies the airport
    # at a point in time and is the key into the coordinate table.
    "OriginAirportID",
    "OriginAirportSeqID",
    "DestAirportID",
    "DestAirportSeqID",
    "CRSDepTime",
    "DepTime",
    "DepDelay",
    "TaxiOut",
    "WheelsOff",
    "WheelsOn",
    "TaxiIn",
    "CRSArrTime",
    "ArrTime",
    "ArrDelay",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CRSElapsedTime",
    "ActualElapsedTime",
    "AirTime",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

# These hold codes or hhmm clock times. Reading them as text keeps
# leading zeros, so "0005" stays five past midnight.
TEXT_COLUMNS = [
    "Reporting_Airline",
    "Tail_Number",
    "Flight_Number_Reporting_Airline",
    "Origin",
    "Dest",
    "CRSDepTime",
    "DepTime",
    "WheelsOff",
    "WheelsOn",
    "CRSArrTime",
    "ArrTime",
    "CancellationCode",
]


def load_month(csv_path):
    """Load the columns RouteCause uses, with no rows removed."""
    text_types = {}
    for column_name in TEXT_COLUMNS:
        text_types[column_name] = "string"

    flights = pd.read_csv(csv_path, usecols=RAW_COLUMNS, dtype=text_types)
    flights = flights[RAW_COLUMNS]
    return clean_flag_columns(flights)


def clean_flag_columns(flights):
    """Turn the 0/1 Cancelled and Diverted columns into True/False."""
    flights = flights.copy()
    flights["Cancelled"] = flights["Cancelled"] == 1
    flights["Diverted"] = flights["Diverted"] == 1
    return flights
