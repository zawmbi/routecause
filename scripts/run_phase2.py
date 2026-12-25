"""Phase 2: trace every late arrival back to where its delay started.

Reads the legs table that Phase 1 saved, builds the table of late
flights and their source legs, prints the checks and summaries, and
saves Parquet.

Usage:
    python scripts/run_phase2.py <legs.parquet> <output_folder>
"""

import sys
from pathlib import Path

import pandas as pd

# Let the script import the routecause package from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routecause.causes import describe_reported_causes  # noqa: E402
from routecause.delay_sources import (  # noqa: E402
    add_source_leg_facts,
    check_minutes_add_up,
    scheduled_departure_hour,
    summarize_sources,
    trace_all_delays,
)

# Arrivals this late are the ones DOT counts as delayed, and the only
# ones with airline-reported causes.
LATE_THRESHOLD_MINUTES = 15

# A group needs this many flights before its ratio is worth ranking.
MINIMUM_FLIGHTS_TO_RANK = 500


def print_section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def format_share(part, whole):
    if whole == 0:
        return "n/a"
    return f"{part / whole * 100:.1f}%"


def format_minutes(minutes):
    return f"{minutes:,.0f}"


def report_coverage(legs, delay_sources):
    print_section("Late arrivals traced")
    late = legs[legs["ArrDelay"] > 0]
    late_in_chains = late[late["chain_id"].notna()]
    late_outside = late[late["chain_id"].isna()]
    print(
        f"Arrivals after schedule: {len(late):,} flights, "
        f"{format_minutes(late['ArrDelay'].sum())} minutes"
    )
    print(
        f"  in a chain, so traced: {len(late_in_chains):,} flights, "
        f"{format_minutes(late_in_chains['ArrDelay'].sum())} minutes"
    )
    print(
        f"  not in a chain (no usable tail value), not traced: "
        f"{len(late_outside):,} flights, "
        f"{format_minutes(late_outside['ArrDelay'].sum())} minutes"
    )

    result = check_minutes_add_up(delay_sources, legs)
    print()
    print(
        f"Check: traced minutes add up to ArrDelay for {result['matching']:,} of "
        f"{result['late_arrivals']:,} traced flights"
    )
    print("Rows in the traced table:", f"{len(delay_sources):,}")


def report_where_minutes_come_from(legs, delay_sources, minimum_arr_delay, title):
    """Split late minutes into new on the flight and inherited from earlier."""
    print_section(title)
    with_delay = delay_sources.merge(
        legs.loc[legs["chain_id"].notna(), ["chain_id", "leg_seq", "ArrDelay"]],
        on=["chain_id", "leg_seq"],
        how="left",
    )
    rows = with_delay[with_delay["ArrDelay"] >= minimum_arr_delay]
    flights = rows[["chain_id", "leg_seq"]].drop_duplicates()
    flights_inheriting = rows.loc[rows["legs_back"] > 0, ["chain_id", "leg_seq"]]
    flights_inheriting = flights_inheriting.drop_duplicates()
    total_minutes = rows["minutes"].sum()

    print(f"Flights: {len(flights):,}")
    print(
        f"Flights that inherited some of their delay: {len(flights_inheriting):,} "
        f"({format_share(len(flights_inheriting), len(flights))})"
    )
    print(f"Late minutes in total: {format_minutes(total_minutes)}")
    print()
    print("Late minutes by how many legs back they first appeared:")
    labels = ["0 (new on the flight itself)", "1", "2", "3", "4", "5 or more"]
    for position, label in enumerate(labels):
        if position < 5:
            in_bucket = rows["legs_back"] == position
        else:
            in_bucket = rows["legs_back"] >= 5
        minutes = rows.loc[in_bucket, "minutes"].sum()
        print(
            f"  {label:<30} {format_minutes(minutes):>12}  "
            f"{format_share(minutes, total_minutes):>6}"
        )


def report_chain_starts(legs, delay_sources):
    print_section("How far back the walk could go")
    print("New delay minutes by how the source leg joins its chain. Only")
    print("'linked' legs have a known previous leg. On every other label the")
    print("aircraft's earlier history was not followed, so delay counted as")
    print("new there may really have started earlier.")
    print()
    new_minutes = delay_sources[delay_sources["legs_back"] == 0]
    new_minutes = add_source_leg_facts(new_minutes, legs, ["break_reason"])
    by_label = new_minutes.groupby("break_reason")["minutes"].sum()
    by_label = by_label.sort_values(ascending=False)
    total = by_label.sum()
    for label, minutes in by_label.items():
        print(
            f"  {label:<36} {format_minutes(minutes):>12}  "
            f"{format_share(minutes, total):>6}"
        )


def rounded_for_display(summary):
    """Whole minutes and a two-decimal ratio, for printing only."""
    shown = summary.copy()
    shown["new_delay_minutes"] = shown["new_delay_minutes"].round(0).astype("int64")
    shown["passed_on_minutes"] = shown["passed_on_minutes"].round(0).astype("int64")
    shown["passed_on_per_new_minute"] = shown["passed_on_per_new_minute"].round(2)
    return shown


def report_summaries(by_airport, by_carrier, by_hour):
    print_section("Airports where delay starts: top 20 by minutes passed on")
    print("Grouped by the airport the SOURCE leg departed from.")
    print("passed_on_minutes = minutes later flights of the same aircraft inherited.")
    print()
    top_airports = by_airport.sort_values("passed_on_minutes", ascending=False).head(20)
    print(rounded_for_display(top_airports).to_string(index=False))

    print_section(
        f"Airports: top 15 by minutes passed on per new minute "
        f"({MINIMUM_FLIGHTS_TO_RANK:,}+ flights)"
    )
    busy_airports = by_airport[by_airport["flights"] >= MINIMUM_FLIGHTS_TO_RANK]
    top_ratios = busy_airports.sort_values(
        "passed_on_per_new_minute", ascending=False
    ).head(15)
    print(rounded_for_display(top_ratios).to_string(index=False))

    print_section("Carriers (the carrier flying the source leg)")
    carriers = by_carrier.sort_values("passed_on_minutes", ascending=False)
    print(rounded_for_display(carriers).to_string(index=False))

    print_section("Scheduled local departure hour of the source leg")
    hours = by_hour.sort_values("sched_dep_hour")
    print(rounded_for_display(hours).to_string(index=False))


def report_example(legs, delay_sources):
    """Show one late flight whose delay came from several earlier legs."""
    print_section("Example: one late arrival and its source legs")
    # Rule: among source rows of 10 minutes or more, the late flight with
    # the most of them. Ties go to the first chain_id.
    sizeable = delay_sources[delay_sources["minutes"] >= 10]
    if len(sizeable) == 0:
        print("No late flight with a source of 10 minutes or more.")
        return
    sources_per_flight = sizeable.groupby(["chain_id", "leg_seq"]).size()
    chain_id, leg_seq = sources_per_flight.idxmax()

    in_chains = legs[legs["chain_id"].notna()]
    late_flight = in_chains[
        (in_chains["chain_id"] == chain_id) & (in_chains["leg_seq"] == leg_seq)
    ].iloc[0]
    print(
        f"{late_flight['Reporting_Airline']}"
        f"{late_flight['Flight_Number_Reporting_Airline']} "
        f"{late_flight['Origin']}-{late_flight['Dest']} on {late_flight['FlightDate']}, "
        f"chain {chain_id} leg {leg_seq}, "
        f"arrived {late_flight['ArrDelay']:.0f} minutes late."
    )
    print("Reported causes:", describe_reported_causes(late_flight))
    print()

    rows = delay_sources[
        (delay_sources["chain_id"] == chain_id) & (delay_sources["leg_seq"] == leg_seq)
    ]
    rows = add_source_leg_facts(
        rows,
        legs,
        [
            "Reporting_Airline",
            "Flight_Number_Reporting_Airline",
            "Origin",
            "Dest",
            "ArrDelay",
            "new_delay",
            "break_reason",
        ],
    )
    rows["source_flight"] = (
        rows["Reporting_Airline"] + rows["Flight_Number_Reporting_Airline"]
    )
    rows["minutes"] = rows["minutes"].round(1)
    columns_to_show = [
        "source_leg_seq",
        "legs_back",
        "source_flight",
        "Origin",
        "Dest",
        "ArrDelay",
        "new_delay",
        "minutes",
        "break_reason",
    ]
    print(rows[columns_to_show].to_string(index=False))
    print(f"Minutes add up to {rows['minutes'].sum():.0f}.")


def save_parquet(legs, delay_sources, summaries, output_folder):
    first_date = pd.to_datetime(legs["FlightDate"]).min()
    partition = f"year={first_date.year}/month={first_date.month}"

    sources_folder = Path(output_folder) / "delay_sources" / partition
    sources_folder.mkdir(parents=True, exist_ok=True)
    sources_path = sources_folder / "delay_sources.parquet"
    delay_sources.to_parquet(sources_path, index=False)

    summaries_folder = Path(output_folder) / "delay_source_summaries" / partition
    summaries_folder.mkdir(parents=True, exist_ok=True)
    for summary_name, summary in summaries.items():
        summary.to_parquet(summaries_folder / f"{summary_name}.parquet", index=False)

    print_section("Saved")
    print(sources_path, f"({len(delay_sources):,} rows)")
    print(summaries_folder)


def main():
    legs_path = sys.argv[1]
    output_folder = sys.argv[2]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)

    legs = pd.read_parquet(legs_path)
    legs["sched_dep_hour"] = scheduled_departure_hour(legs)
    print("Rows in legs table:", f"{len(legs):,}")

    delay_sources = trace_all_delays(legs)

    report_coverage(legs, delay_sources)
    report_where_minutes_come_from(
        legs, delay_sources, 0, "Where late minutes come from: every arrival after schedule"
    )
    report_where_minutes_come_from(
        legs,
        delay_sources,
        LATE_THRESHOLD_MINUTES,
        f"Where late minutes come from: arrivals {LATE_THRESHOLD_MINUTES}+ minutes late",
    )
    report_chain_starts(legs, delay_sources)

    summaries = {
        "by_airport": summarize_sources(delay_sources, legs, "Origin"),
        "by_carrier": summarize_sources(delay_sources, legs, "Reporting_Airline"),
        "by_hour": summarize_sources(delay_sources, legs, "sched_dep_hour"),
    }
    report_summaries(
        summaries["by_airport"], summaries["by_carrier"], summaries["by_hour"]
    )
    report_example(legs, delay_sources)
    save_parquet(legs, delay_sources, summaries, output_folder)


if __name__ == "__main__":
    main()
