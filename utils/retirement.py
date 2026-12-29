"""Earliest retirement age from simulated market scenarios, independent of Streamlit.

Everything is worked out in today's dollars, so each scenario grows savings by the return
left after inflation; in_future_dollars converts the results to the money of each year.
Deposits are made at month-end until retirement, and equal withdrawals at month-end after
it. A retirement age works in a scenario when savings pay every withdrawal and still hold
the amount to leave behind at the end of the plan.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils.income_tax import TaxProfile, withdrawals_with_tax
from utils.tax_tables import TAX_YEAR


SCENARIOS = 5_000
SEED = 42


@dataclass(frozen=True)
class RetirementPlan:
    """What a household has, saves, and needs until its end_age birthday, in today's dollars.

    Saving, income, Social Security, and the legacy all rise with inflation. annual_return
    includes inflation. income_needed is after tax when taxes is set; otherwise it must
    already cover taxes. annual_benefit is Social Security as claimed, paid from benefit_age.
    """

    current_age: int
    end_age: int
    savings: float
    monthly_saving: float
    income_needed: float
    legacy: float = 0.0
    annual_benefit: float = 0.0
    benefit_age: int = 67
    taxes: TaxProfile | None = None
    annual_return: float = .06
    inflation: float = .03
    # Close to the history of 60% US stocks and 40% bonds: 11.3% a year from July 1926 to November 2018, and 9.5% from 1976.
    # Measured from monthly Fama-French US stock returns, and bond returns approximated from Moody's Aaa yields at a five-year duration.
    volatility: float = .11
    start_year: int = TAX_YEAR

    def __post_init__(self):
        if not 18 <= self.current_age < self.end_age <= 110:
            raise ValueError("Your plan must end after your current age and no later than age 110.")
        for name, amount in [
            ("Savings", self.savings), ("Monthly saving", self.monthly_saving), ("Annual income needed", self.income_needed),
            ("Amount to leave behind", self.legacy), ("Social Security", self.annual_benefit),
        ]:
            if not np.isfinite(amount) or amount < 0:
                raise ValueError(f"{name} must be zero or more.")
        if not -.5 < self.annual_return <= .5 or not 0 <= self.volatility <= 1:
            raise ValueError("Returns must be between -50% and 50%, and volatility between 0% and 100%.")
        if not 0 <= self.inflation <= .2:
            raise ValueError("Inflation must be between 0% and 20%.")

    @property
    def ages(self) -> pd.RangeIndex:
        """Every whole-year age that starts before the plan ends."""
        return pd.RangeIndex(self.current_age, self.end_age, name="Age")

    @property
    def real_return(self) -> float:
        """Yearly growth in what savings can buy, after inflation."""
        return (1 + self.annual_return) / (1 + self.inflation) - 1


def income_schedule(plan: RetirementPlan) -> pd.DataFrame:
    """Return yearly retirement income and taxes for each age, for someone already retired by then.

    Nothing here depends on market results or on when retirement starts, which is what
    lets one pass over the scenarios test every retirement age.
    """
    ages = plan.ages.to_numpy()
    offset = np.arange(len(ages))
    needed = np.full(len(ages), float(plan.income_needed))
    benefits = np.where(ages >= plan.benefit_age, float(plan.annual_benefit), 0.0)
    if plan.taxes is None:
        withdrawals, federal, state = np.maximum(needed - benefits, 0), np.zeros(len(ages)), np.zeros(len(ages))
    else:
        withdrawals, federal, state = withdrawals_with_tax(
            needed, benefits, ages, plan.start_year + offset, plan.taxes, (1 + plan.inflation) ** -offset)
    return pd.DataFrame({
        "Income needed": needed, "Social Security": benefits, "Withdrawal": withdrawals,
        "Federal income tax": federal, "State income tax": state,
    }, index=plan.ages)


def in_future_dollars(amounts: pd.DataFrame, plan: RetirementPlan) -> pd.DataFrame:
    """Convert amounts by age from today's dollars to the dollars of the year each age begins."""
    return amounts.mul((1 + plan.inflation) ** (amounts.index.to_numpy() - plan.current_age), axis=0)


def market_scenarios(plan: RetirementPlan, scenarios: int = SCENARIOS, seed: int = SEED) -> np.ndarray:
    """Return growth after inflation of $1 for every month (rows) and scenario (columns).

    Months are independent draws around the plan's compound yearly return.
    """
    growth = np.random.default_rng(seed).standard_normal((len(plan.ages) * 12, scenarios))
    growth *= plan.volatility / np.sqrt(12)
    growth += np.log1p(plan.real_return) / 12
    return np.exp(growth, out=growth)


def retirement_chances(plan: RetirementPlan, growth: np.ndarray) -> pd.Series:
    """Return the share of scenarios in which retiring at each age works.

    Stepping backward from the end of the plan gives the least savings that would have
    been enough at each age in each scenario. Retiring then works if savings built up by
    that age are at least that much.
    """
    withdrawals = income_schedule(plan)["Withdrawal"].to_numpy() / 12
    saved = np.empty((len(plan.ages), growth.shape[1]))
    balance = np.full(growth.shape[1], float(plan.savings))
    for month, factor in enumerate(growth):
        if month % 12 == 0:
            saved[month // 12] = balance
        balance = balance * factor + plan.monthly_saving

    chances = np.empty(len(plan.ages))
    enough = np.full(growth.shape[1], float(plan.legacy))
    for month in range(len(growth) - 1, -1, -1):
        enough = (enough + withdrawals[month // 12]) / growth[month]
        if month % 12 == 0:
            chances[month // 12] = np.mean(saved[month // 12] >= enough)
    return pd.Series(chances, index=plan.ages, name="Chance of success")


def earliest_age(chances: pd.Series, confidence: float) -> int | None:
    """Return the first retirement age whose chance of success reaches confidence, if any."""
    reached = chances.index[chances >= confidence]
    return int(reached[0]) if len(reached) else None


def balances_by_age(plan: RetirementPlan, growth: np.ndarray, retirement_age: int, confidence: float = .9) -> pd.DataFrame:
    """Return percentiles of savings at each birthday when retiring at retirement_age.

    The last column is the least held in the confidence share of scenarios. When the chance
    of success reaches that confidence, it ends at or above the amount to leave behind.
    Savings that run out stay at zero.
    """
    percentiles = [10, 25, 50, 75, 90, 100 * (1 - confidence)]
    withdrawals = income_schedule(plan)["Withdrawal"].to_numpy() / 12
    balance = np.full(growth.shape[1], float(plan.savings))
    rows = [np.full(len(percentiles), float(plan.savings))]
    for month, factor in enumerate(growth):
        working = month < (retirement_age - plan.current_age) * 12
        balance = np.maximum(balance * factor + (plan.monthly_saving if working else -withdrawals[month // 12]), 0)
        if month % 12 == 11:
            rows.append(np.percentile(balance, percentiles, method="higher"))  # An actual scenario, so no fewer than the stated share have this much.
    return pd.DataFrame(
        rows, columns=["10th percentile", "25th percentile", "Median", "75th percentile", "90th percentile", f"Savings, {confidence:.0%} confidence"],
        index=pd.RangeIndex(plan.current_age, plan.end_age + 1, name="Age"),
    )
