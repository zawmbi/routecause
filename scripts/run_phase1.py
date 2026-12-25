"""Phase 1: clean one month, rebuild chains, save Parquet, print checks.

Usage:
    python scripts/run_phase1.py <bts_month.csv> <airport_timezones.csv> <output_folder>
"""

import sys
from pathlib import Path

import pandas as pd

# Let the script import the routecause package from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routecause.airports import load_airport_coordinates  # noqa: E402
from routecause.causes import (  # noqa: E402
    CAUSE_REPORTED,
    describe_reported_causes,
    share_of_causes_matching_arrival_delay,
)
from routecause.chains import NO_BREAK  # noqa: E402
from routecause.load import load_month  # noqa: E402
from routecause.metrics import summarize_metrics  # noqa: E402
from routecause.pipeline import build_legs  # noqa: E402
from routecause.shared_tails import summarize_split_tails  # noqa: E402
from routecause.tails import count_air_overlaps_by_tail, summarize_tail_status  # noqa: E402
from routecause.timezones import load_airport_timezones, utc_to_local_text  # noqa: E402
from routecause.trace import get_chain, trace_back  # noqa: E402
from routecause.validate import (  # noqa: E402
    airport_continuity,
    propagated_versus_late_aircraft,
    timestamp_cross_checks,
    turn_time_checks,
)


def print_section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def format_share(share):
    return f"{share * 100:.2f}%"


def report_tail_cleaning(raw_flights, legs):
    print_section("Tail values")
    print(summarize_tail_status(legs).to_string(index=False))

    overlaps_by_tail = count_air_overlaps_by_tail(legs)
    print()
    print("Tail values with any in-the-air overlap:", len(overlaps_by_tail))
    print("In-the-air overlaps in total:", int(overlaps_by_tail.sum()))
    print("Overlaps per tail value, for every tail value that has one:")
    print(overlaps_by_tail.sort_values(ascending=False).to_string())

    print()
    print("Tail values split into two aircraft, one row per aircraft.")
    print("uncertain_legs: both aircraft were at the airport, so the chain")
    print("is broken there. overlaps_left: in-the-air overlaps after the split.")
    print(summarize_split_tails(legs).to_string(index=False))

    excluded = legs[legs["tail_status"] == "simultaneous_flights"]
    print()
    print("Tail values still excluded for simultaneous flights:")
    print(sorted(excluded["Tail_Number"].unique()))

    only_cancelled = legs[legs["tail_only_cancelled"]]
    print()
    print("Tail values whose every flight was cancelled (flagged, kept):")
    print(only_cancelled.groupby("Tail_Number").size().to_string())

    # Did uppercasing merge any value into a tail that already existed?
    raw_tails = raw_flights["Tail_Number"].fillna("")
    changed_by_cleaning = raw_tails[raw_tails != legs["Tail_Number"]].unique()
    untouched_values = set(raw_tails[raw_tails == legs["Tail_Number"]].unique())
    print()
    for raw_value in changed_by_cleaning:
        cleaned_value = raw_value.strip().upper()
        merged = cleaned_value in untouched_values
        flights_under_cleaned = int((legs["Tail_Number"] == cleaned_value).sum())
        print(
            f"Raw tail '{raw_value}' became '{cleaned_value}'. "
            f"Merged with an existing tail: {merged}. "
            f"Flights now under '{cleaned_value}': {flights_under_cleaned}"
        )


def report_timestamp_checks(legs):
    print_section("Built timestamps compared with clock times in the file")
    for check_name, result in timestamp_cross_checks(legs).items():
        print(
            f"{check_name}: {result['matching']:,} of {result['compared']:,} "
            f"match ({format_share(result['share'])})"
        )


def report_cause_checks(legs):
    print_section("Cause fields")
    print(legs["cause_status"].value_counts().to_string())
    late_without_causes = legs[
        (legs["ArrDelay"] >= 15) & (legs["cause_status"] != CAUSE_REPORTED)
    ]
    print("Arrivals 15+ minutes late with no causes:", len(late_without_causes))
    result = share_of_causes_matching_arrival_delay(legs)
    print(
        f"Reported causes that add up exactly to ArrDelay: "
        f"{format_share(result['share'])} of {result['flights']:,} flights"
    )


def report_validation(legs):
    print_section("Validation 1: destination equals next origin")
    continuity = airport_continuity(legs)
    print(
        f"All consecutive leg pairs: {continuity['all_matching']:,} of "
        f"{continuity['all_pairs']:,} ({format_share(continuity['all_share'])})"
    )
    print(
        f"Pairs with no cancelled or diverted leg: {continuity['flown_matching']:,} of "
        f"{continuity['flown_pairs']:,} ({format_share(continuity['flown_share'])})"
    )

    print_section("Validation 2: no overlaps or negative turns inside chains")
    turns = turn_time_checks(legs)
    print("Linked legs:", f"{turns['linked_legs']:,}")
    print("Negative scheduled turns inside chains:", turns["negative_scheduled_turns"])
    print("Negative actual turns inside chains:", turns["negative_actual_turns"])
    print("Legs by chain link or break reason (empty = not in any chain):")
    print(turns["break_reason_counts"].to_string())
    linked = legs[legs["break_reason"] == NO_BREAK]
    print("Scheduled turn minutes, linked legs, percentiles:")
    print(linked["sched_turn_minutes"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]).to_string())
    print("Actual turn minutes, linked legs, percentiles:")
    print(linked["actual_turn_minutes"].quantile([0.01, 0.05, 0.5, 0.95, 0.99]).to_string())
    print("Chains:", legs["chain_id"].nunique())
    legs_per_chain = legs.groupby("chain_id").size()
    print("Legs per chain, percentiles:")
    print(legs_per_chain.quantile([0.25, 0.5, 0.75, 0.95, 1.0]).to_string())

    print_section("Validation 3: propagated minutes vs reported LateAircraftDelay")
    comparison = propagated_versus_late_aircraft(legs)
    print("Linked legs with reported causes:", f"{comparison['legs_compared']:,}")
    print("Pearson correlation:", round(comparison["pearson_correlation"], 3))
    print("Spearman correlation:", round(comparison["spearman_correlation"], 3))
    print("Computed minus reported, percentiles (minutes):")
    print(comparison["difference_percentiles"].to_string())
    print("Within 5 minutes:", format_share(comparison["share_within_5_minutes"]))
    print("Within 15 minutes:", format_share(comparison["share_within_15_minutes"]))
    print("Both zero:", f"{comparison['both_zero']:,}")
    print("Both above zero:", f"{comparison['both_positive']:,}")
    print("Computed above zero, reported zero:", f"{comparison['computed_only']:,}")
    print("Computed zero, reported above zero:", f"{comparison['reported_only']:,}")


def report_metrics(legs):
    print_section("Metrics, all carriers (rate, then count / sample size)")
    for metric_name, result in summarize_metrics(legs).items():
        print(
            f"{metric_name}: {format_share(result['rate'])} "
            f"({result['numerator']:,} / {result['denominator']:,})"
        )
    minimum_turns = legs["min_turn_basis"].value_counts(dropna=False)
    print()
    print("Minimum turn basis per leg (empty = not in any chain):")
    print(minimum_turns.to_string())


def pick_example_chain(legs, carrier, airport):
    """First chain (by chain_id) that shows delay being passed along.

    Rule: every leg is flown by the carrier, at least 4 legs, the chain
    touches the airport if one is given, one leg arrives 30+ minutes late
    with reported causes, and a later leg inherits some of it.
    """
    in_chains = legs[legs["chain_id"].notna()]
    for chain_id, chain in in_chains.groupby("chain_id"):
        if len(chain) < 4:
            continue
        if not (chain["Reporting_Airline"] == carrier).all():
            continue
        if airport is not None:
            touches_airport = (chain["Origin"] == airport) | (chain["Dest"] == airport)
            if not touches_airport.any():
                continue
        late_with_causes = (chain["ArrDelay"] >= 30) & (
            chain["cause_status"] == CAUSE_REPORTED
        )
        if not late_with_causes.any():
            continue
        if not (chain["propagated_delay"] > 0).any():
            continue
        return chain_id
    return None


def print_chain(legs, chain_id):
    chain = get_chain(legs, chain_id).copy()
    chain["flight"] = (
        chain["Reporting_Airline"] + chain["Flight_Number_Reporting_Airline"]
    )
    chain["sched_dep_local"] = utc_to_local_text(
        chain["sched_dep_utc"], chain["origin_tz"], "%m-%d %H:%M"
    )
    chain["actual_dep_local"] = utc_to_local_text(
        chain["actual_dep_utc"], chain["origin_tz"], "%m-%d %H:%M"
    )
    causes = []
    for _, leg in chain.iterrows():
        causes.append(describe_reported_causes(leg))
    chain["reported_causes"] = causes

    columns_to_show = [
        "leg_seq",
        "flight",
        "Origin",
        "Dest",
        "sched_dep_local",
        "actual_dep_local",
        "DepDelay",
        "ArrDelay",
        "sched_turn_minutes",
        "slack_minutes",
        "propagated_delay",
        "new_delay",
        "ground_absorbed",
        "air_absorbed",
        "reported_causes",
    ]
    print(f"Chain {chain_id}  (starts: {chain.iloc[0]['break_reason']})")
    print(chain[columns_to_show].to_string(index=False))

    # Trace from the leg that inherited the most delay, so the walk
    # backward has something to follow.
    inherited = chain["propagated_delay"].fillna(0)
    if inherited.max() > 0:
        start_leg = int(chain.loc[inherited.idxmax(), "leg_seq"])
        print(f"Trace back from leg {start_leg}:")
        print(trace_back(legs, chain_id, start_leg).to_string(index=False))
    print()


def report_examples(legs):
    print_section("Three example chains")
    choices = [("UA", "ORD"), ("OO", "ORD"), ("DL", None)]
    for carrier, airport in choices:
        chain_id = pick_example_chain(legs, carrier, airport)
        if chain_id is None:
            print(f"No chain found for {carrier} {airport}")
            continue
        print_chain(legs, chain_id)


def save_parquet(legs, carrier_airport_turns, carrier_turns, output_folder):
    first_date = pd.to_datetime(legs["FlightDate"]).min()
    partition_folder = (
        Path(output_folder)
        / "legs"
        / f"year={first_date.year}"
        / f"month={first_date.month}"
    )
    partition_folder.mkdir(parents=True, exist_ok=True)
    legs_path = partition_folder / "legs.parquet"
    legs.to_parquet(legs_path, index=False)

    turns_folder = Path(output_folder) / "minimum_turns"
    turns_folder.mkdir(parents=True, exist_ok=True)
    carrier_airport_turns.to_parquet(
        turns_folder / "carrier_airport.parquet", index=False
    )
    carrier_turns.to_parquet(turns_folder / "carrier.parquet", index=False)

    print_section("Saved")
    print(legs_path, f"({len(legs):,} rows, {len(legs.columns)} columns)")
    print(turns_folder)


def main():
    csv_path = sys.argv[1]
    timezone_path = sys.argv[2]
    output_folder = sys.argv[3]

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)

    raw_flights = load_month(csv_path)
    zone_by_airport = load_airport_timezones(timezone_path)
    # The time zone table also holds each airport's coordinates.
    coordinates_by_airport = load_airport_coordinates(timezone_path)
    legs, carrier_airport_turns, carrier_turns = build_legs(
        raw_flights, zone_by_airport, coordinates_by_airport
    )

    print("Rows in file:", f"{len(raw_flights):,}")
    print("Rows in output:", f"{len(legs):,}")

    report_tail_cleaning(raw_flights, legs)
    report_timestamp_checks(legs)
    report_cause_checks(legs)
    report_validation(legs)
    report_metrics(legs)
    report_examples(legs)
    save_parquet(legs, carrier_airport_turns, carrier_turns, output_folder)


if __name__ == "__main__":
    main()
