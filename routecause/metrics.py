"""On-time metrics, with the sample size beside every rate.

These use ALL flights in the table, including flights whose tail value
is blank or excluded from chains. Only first-flight-of-day D0 needs a
usable tail value.
"""


def make_rate(numerator, denominator):
    if denominator == 0:
        return {"rate": None, "numerator": 0, "denominator": 0}
    return {
        "rate": numerator / denominator,
        "numerator": int(numerator),
        "denominator": int(denominator),
    }


def d0(flights):
    """Share of departures that left at or before scheduled time."""
    departed = flights[flights["DepDelay"].notna()]
    on_time = departed["DepDelay"] <= 0
    return make_rate(on_time.sum(), len(departed))


def a14(flights):
    """Share of arrivals within 14 minutes of schedule.

    Arrivals are flights with an ArrDelay. Cancelled and diverted flights
    have none, which is why completion factor is shown beside this.
    """
    arrived = flights[flights["ArrDelay"].notna()]
    on_time = arrived["ArrDelay"] <= 14
    return make_rate(on_time.sum(), len(arrived))


def completion_factor(flights):
    """Flights operated divided by flights scheduled."""
    operated = ~flights["Cancelled"]
    return make_rate(operated.sum(), len(flights))


def first_flight_d0(flights):
    """D0 for each aircraft's first departure of the day."""
    first_departures = flights[flights["is_first_departure_of_day"] == True]  # noqa: E712
    return d0(first_departures)


def summarize_metrics(flights):
    return {
        "D0": d0(flights),
        "A14": a14(flights),
        "completion_factor": completion_factor(flights),
        "first_flight_D0": first_flight_d0(flights),
    }
