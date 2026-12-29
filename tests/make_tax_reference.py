"""Recreate tests/tax_reference.csv: PolicyEngine's 2026 income taxes for sample retired households.

Each row is a household and each state column is its income tax there. test_income_tax.py
compares the app with this file. PolicyEngine-US is large and not needed by the app, so
install it in an environment of its own (on Windows, use Scripts instead of bin):

    python -m venv ../tax-reference
    ../tax-reference/bin/python -m pip install policyengine-us==2.273.0
    ../tax-reference/bin/python tests/make_tax_reference.py

Couples split withdrawals and gains evenly, and Social Security between those aged 62 or
over. Medicare premiums and marketplace credits are switched off because the app leaves
them out.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from policyengine_us import Microsimulation


YEAR = 2026
OUTPUT = Path(__file__).with_name("tax_reference.csv")
INPUTS = ["age", "spouse_age", "pretax", "ira", "benefits", "gains"]  # A spouse_age of 0 is a single filer, and ira is the part of pretax from an IRA.
STATE_FIPS = {
    "AL": 1, "AK": 2, "AZ": 4, "AR": 5, "CA": 6, "CO": 8, "CT": 9, "DE": 10, "DC": 11, "FL": 12, "GA": 13, "HI": 15, "ID": 16, "IL": 17, "IN": 18, "IA": 19,
    "KS": 20, "KY": 21, "LA": 22, "ME": 23, "MD": 24, "MA": 25, "MI": 26, "MN": 27, "MS": 28, "MO": 29, "MT": 30, "NE": 31, "NV": 32, "NH": 33, "NJ": 34,
    "NM": 35, "NY": 36, "NC": 37, "ND": 38, "OH": 39, "OK": 40, "OR": 41, "PA": 42, "RI": 44, "SC": 45, "SD": 46, "TN": 47, "TX": 48, "UT": 49, "VT": 50,
    "VA": 51, "WA": 53, "WV": 54, "WI": 55, "WY": 56,
}


def sample_households() -> pd.DataFrame:
    rows = []
    for age, couple in product((50, 57, 61, 63, 66, 70), (False, True)):
        spouse = age if couple else 0
        social_security = (0, 24_000, 48_000) if age >= 62 else (0,)
        rows += [(age, spouse, pretax, 0, benefits, 0)
                 for pretax, benefits in product((0, 15_000, 30_000, 50_000, 75_000, 100_000, 140_000, 200_000), social_security) if pretax + benefits]
        if age in (57, 66):
            rows += [(age, spouse, pretax, 0, benefits, 20_000) for pretax, benefits in product((0, 30_000, 75_000, 140_000), social_security[:2])]
            rows += [(age, spouse, pretax, 0, 0, gains) for pretax, gains in product((0, 50_000), (50_000, 100_000, 200_000, 400_000))]
        if age in (57, 66, 70):
            rows += [(age, spouse, pretax, pretax, benefits, 0) for pretax, benefits in product((30_000, 75_000, 140_000), social_security[:2])]
    rows += [(age, spouse, pretax, 0, benefits, 0)
             for (age, spouse), pretax, benefits in product(((66, 60), (70, 63), (63, 57)), (30_000, 75_000, 140_000), (0, 24_000))]
    return pd.DataFrame(rows, columns=INPUTS)


def reference_taxes(households: pd.DataFrame) -> pd.DataFrame:
    """Return federal tax and each state's tax for every household."""
    grid = households.merge(pd.DataFrame({"state": list(STATE_FIPS)}), how="cross")
    unit = np.repeat(np.arange(len(grid)), 1 + (grid["spouse_age"] > 0))
    spouse = np.r_[False, unit[1:] == unit[:-1]]
    people = grid.iloc[unit].reset_index(drop=True)
    age = people["age"].where(~spouse, people["spouse_age"])
    share = 1 / (1 + (people["spouse_age"] > 0))
    claims = age >= 62
    values = {
        "person_id": np.arange(len(people)), "age": age.astype(float), "is_tax_unit_head": ~spouse, "is_tax_unit_spouse": spouse,
        "taxable_401k_distributions": (people["pretax"] - people["ira"]) * share, "taxable_ira_distributions": people["ira"] * share,
        "social_security_retirement": people["benefits"] * claims / claims.groupby(unit).transform("sum").clip(lower=1),
        "long_term_capital_gains": people["gains"] * share, "state_fips": people["state"].map(STATE_FIPS), "household_weight": 1.0,
        "medicare_part_b_enrolled": False, "takes_up_aca_if_eligible": False,
        **{f"person_{group}_id": unit for group in ("household", "tax_unit", "spm_unit", "family", "marital_unit")},
    }
    simulation = Microsimulation(dataset=pd.DataFrame(values).add_suffix(f"__{YEAR}"))
    for name in ("income_tax", "state_income_tax"):
        grid[name] = np.asarray(simulation.calculate(name, YEAR, map_to="tax_unit"), dtype=float)
    states = grid["state_income_tax"].to_numpy().reshape(len(households), -1).clip(min=0)  # The app counts no refunds.
    federal = grid["income_tax"].to_numpy().reshape(len(households), -1)[:, list(STATE_FIPS).index("TX")].clip(min=0)
    return pd.DataFrame(states, columns=list(STATE_FIPS)).assign(federal=federal)[["federal", *STATE_FIPS]]


if __name__ == "__main__":
    households = sample_households()
    households.join(reference_taxes(households).round().astype(int)).to_csv(OUTPUT, index=False)
    print(f"Wrote {len(households)} households in {len(STATE_FIPS)} jurisdictions to {OUTPUT}")
