"""Trace a late flight back along its chain."""

import pandas as pd

from routecause.causes import describe_reported_causes


def get_chain(legs, chain_id):
    """All legs of one chain, in the order flown."""
    chain = legs[legs["chain_id"] == chain_id]
    return chain.sort_values("leg_seq")


def trace_back(legs, chain_id, leg_seq):
    """Walk backward from one leg and list where its delay first appeared.

    Starting at the chosen leg, report each leg that added new delay. Keep
    walking to the previous leg only while delay was inherited. Stop at
    the first leg that inherited nothing, or at the start of the chain.

    The output reports the airline's cause categories as they were filed.
    It does not say what caused the delay.
    """
    chain = get_chain(legs, chain_id)
    chain = chain[chain["leg_seq"] <= leg_seq]

    findings = []
    for _, leg in chain.iloc[::-1].iterrows():
        new_delay = leg["new_delay"]
        if pd.notna(new_delay) and new_delay > 0:
            findings.append(
                {
                    "leg_seq": int(leg["leg_seq"]),
                    "carrier": leg["Reporting_Airline"],
                    "flight_number": leg["Flight_Number_Reporting_Airline"],
                    "origin": leg["Origin"],
                    "dest": leg["Dest"],
                    "arr_delay": leg["ArrDelay"],
                    "new_delay": new_delay,
                    "propagated_delay": leg["propagated_delay"],
                    "reported_causes": describe_reported_causes(leg),
                    "chain_start_reason": leg["break_reason"],
                }
            )

        inherited = leg["propagated_delay"]
        if pd.isna(inherited) or inherited <= 0:
            break

    return pd.DataFrame(findings)
