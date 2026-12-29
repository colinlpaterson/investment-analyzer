"""Earliest retirement age from simulated market scenarios, independent of Streamlit.

Everything is worked out in today's dollars, so each scenario grows savings by the return
left after inflation; in_future_dollars converts the results to the money of each year.
Deposits are made at month-end until retirement, and equal withdrawals at month-end after
it. A retirement age works in a scenario when savings pay every withdrawal and still hold
the amount to leave behind at the end of the plan.
"""

from dataclasses import dataclass, replace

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
    is compound and includes inflation. income_needed is after tax when taxes is set;
    otherwise it must already cover taxes. benefits is Social Security as claimed: the age
    each benefit starts and its amount a year.
    """

    current_age: int
    end_age: int
    savings: float
    monthly_saving: float
    income_needed: float
    legacy: float = 0.0
    benefits: tuple[tuple[int, float], ...] = ()
    taxes: TaxProfile | None = None
    annual_return: float = .06
    inflation: float = .03
    # The standard deviation of monthly log returns times the square root of 12. Measured the same way, 60% US stocks and 40% bonds,
    # rebalanced monthly, had 11.3% from July 1926 to November 2018 and 9.5% from 1976. Stocks are the Fama-French US market return.
    # Bond returns are approximated from Moody's Aaa corporate yields at a five-year duration.
    volatility: float = .11
    start_year: int = TAX_YEAR

    def __post_init__(self):
        if not 18 <= self.current_age < self.end_age <= 110:
            raise ValueError("Your plan must end after your current age and no later than age 110.")
        for name, amount in [
            ("Savings", self.savings), ("Monthly saving", self.monthly_saving), ("Annual income needed", self.income_needed),
            ("Amount to leave behind", self.legacy), *(("Social Security", amount) for _, amount in self.benefits),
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
        """Compound yearly growth in what savings can buy, after inflation."""
        return (1 + self.annual_return) / (1 + self.inflation) - 1

    @property
    def average_return(self) -> float:
        """The arithmetic mean of yearly returns, which volatility lifts above the compound return."""
        return (1 + self.annual_return) * np.exp(self.volatility ** 2 / 2) - 1


def income_schedule(plan: RetirementPlan) -> pd.DataFrame:
    """Return yearly retirement income and taxes for each age, for someone already retired by then.

    Nothing here depends on market results or on when retirement starts, which is what
    lets one pass over the scenarios test every retirement age.
    """
    ages = plan.ages.to_numpy()
    offset = np.arange(len(ages))
    needed = np.full(len(ages), float(plan.income_needed))
    benefits = sum((np.where(ages >= start, float(amount), 0.0) for start, amount in plan.benefits), np.zeros(len(ages)))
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

    Months are independent draws, with log returns centered on the plan's compound return.
    """
    growth = np.random.default_rng(seed).standard_normal((len(plan.ages) * 12, scenarios))
    growth *= plan.volatility / np.sqrt(12)
    growth += np.log1p(plan.real_return) / 12
    return np.exp(growth, out=growth)


def _enough_before(enough: np.ndarray, growth: np.ndarray, withdrawals: np.ndarray) -> np.ndarray:
    """Return the savings needed before these months to pay the withdrawals and end with enough."""
    for factor, withdrawal in zip(growth[::-1], withdrawals[::-1]):
        enough = (enough + withdrawal) / factor
    return enough


def retirement_chances(plan: RetirementPlan, growth: np.ndarray, slump: tuple[int, float] | None = None) -> pd.Series:
    """Return the share of scenarios in which retiring at each age works.

    Stepping backward from the end of the plan gives the least savings that would have
    been enough at each age in each scenario. Retiring then works if savings built up by
    that age are at least that much. slump is (years, yearly return after inflation) and
    replaces the plan's return for that long after retiring, whenever that is.
    """
    years = len(plan.ages)
    withdrawals = np.repeat(income_schedule(plan)["Withdrawal"].to_numpy() / 12, 12)
    saved = np.empty((years, growth.shape[1]))
    balance = np.full(growth.shape[1], float(plan.savings))
    for month, factor in enumerate(growth):
        if month % 12 == 0:
            saved[month // 12] = balance
        balance = balance * factor + plan.monthly_saving

    enough = np.empty((years + 1, growth.shape[1]))
    enough[-1] = plan.legacy
    for year in reversed(range(years)):
        months = slice(12 * year, 12 * year + 12)
        enough[year] = _enough_before(enough[year + 1], growth[months], withdrawals[months])
    if slump is not None:
        length, slump_return = slump
        change = ((1 + slump_return) / (1 + plan.real_return)) ** (1 / 12)
        for year in range(years):  # Each age reads only later ages, which still hold what is needed without a slump.
            end = min(year + length, years)
            months = slice(12 * year, 12 * end)
            enough[year] = _enough_before(enough[end], growth[months] * change, withdrawals[months])
    return pd.Series((saved >= enough[:-1]).mean(axis=1), index=plan.ages, name="Chance of success")


def sensitivity(plan: RetirementPlan, growth: np.ndarray) -> pd.DataFrame:
    """Return the chance of success at each retirement age for the plan and one change at a time.

    Every column uses the same draws, so only the change makes a difference. Independent
    months rarely give a long slump, so the last two columns put one just after retiring.
    """
    changes = {
        "As entered": {},
        "Return 1 percentage point lower": {"annual_return": plan.annual_return - .01},
        "Return 1 percentage point higher": {"annual_return": plan.annual_return + .01},
        "Inflation 1 percentage point higher": {"inflation": plan.inflation + .01},
        "Inflation 1 percentage point lower": {"inflation": plan.inflation - .01},
        "Spending 10% higher": {"income_needed": plan.income_needed * 1.1},
        "Spending 10% lower": {"income_needed": plan.income_needed * .9},
    }
    if plan.inflation < .01:
        del changes["Inflation 1 percentage point lower"]
    chances = {}
    for name, change in changes.items():
        changed = replace(plan, **change)
        chances[name] = retirement_chances(changed, growth * ((1 + changed.real_return) / (1 + plan.real_return)) ** (1 / 12))
    chances["No growth after inflation for the first ten years"] = retirement_chances(plan, growth, (10, min(plan.real_return, 0)))
    chances["30% loss in the first year"] = retirement_chances(plan, growth, (1, .7 / (1 + plan.inflation) - 1))
    return pd.DataFrame(chances)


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
