"""Estimated federal and state income tax on retirement income, independent of Streamlit.

The rules are in utils/tax_tables.py. Amounts are NumPy arrays in today's dollars, one
value per year, with an age for each year. A couple files jointly, is the same age, and
splits its income evenly where a state taxes each spouse separately.
"""

from dataclasses import dataclass

import numpy as np

from utils.tax_tables import (
    BENEFIT_TAX_THRESHOLDS, FEDERAL_AGE_65_DEDUCTION, FEDERAL_BRACKETS, FEDERAL_DEDUCTION, FEDERAL_GAINS_BRACKETS, SENIOR_BONUS_DEDUCTION,
    SENIOR_BONUS_LAST_YEAR, SENIOR_BONUS_PHASE_OUT_RATE, SENIOR_BONUS_PHASE_OUT_START, STATES, TAX_YEAR, ByIncome, Pair, Points,
)


@dataclass(frozen=True)
class TaxProfile:
    """How a household files and how each dollar it withdraws is taxed.

    pretax_share is taxed as ordinary income and gain_share as long-term capital gains.
    The rest is untaxed: Roth money and the original cost of taxable investments.
    """

    state: str | None = None  # None leaves out state tax.
    joint: bool = False
    pretax_share: float = 1.0
    gain_share: float = 0.0

    def __post_init__(self):
        if self.state is not None and self.state not in STATES:
            raise ValueError("Choose a state from the list.")
        if not (0 <= self.pretax_share <= 1 and 0 <= self.gain_share <= 1 and self.pretax_share + self.gain_share <= 1 + 1e-9):
            raise ValueError("The shares of savings held in each account type must add up to 100% or less.")


def _progressive_tax(income: np.ndarray, brackets: Points) -> np.ndarray:
    starts, rates = np.array(brackets, dtype=float).T
    return np.maximum(income[..., None] - starts, 0) @ np.diff(rates, prepend=0)


def _by_income(rule: Pair | ByIncome, joint: bool, federal_income: np.ndarray, state_income: np.ndarray):
    if not isinstance(rule, ByIncome):
        return rule[joint]
    incomes, values = zip(*(rule.joint if joint else rule.single))
    return np.interp(state_income if rule.state_income else federal_income, incomes, values)


def _senior_bonus(federal_income: np.ndarray, age: np.ndarray, year: np.ndarray | int, joint: bool) -> np.ndarray:
    reduction = SENIOR_BONUS_PHASE_OUT_RATE[joint] * np.maximum(federal_income - SENIOR_BONUS_PHASE_OUT_START[joint], 0)
    eligible = (age >= 65) & (np.asarray(year) <= SENIOR_BONUS_LAST_YEAR)
    return np.where(eligible, np.maximum(SENIOR_BONUS_DEDUCTION[joint] - reduction, 0), 0)


def taxable_benefits(other_income: np.ndarray, benefits: np.ndarray, joint: bool, threshold_scale: np.ndarray | float = 1.0) -> np.ndarray:
    """Return the Social Security benefits that federal tax applies to, between 0% and 85%.

    threshold_scale shrinks the fixed-dollar thresholds as inflation erodes them.
    """
    first, second = (amount * threshold_scale for amount in BENEFIT_TAX_THRESHOLDS[joint])
    combined = other_income + benefits / 2
    half_taxed = np.minimum(benefits, np.clip(combined - first, 0, second - first)) / 2
    return np.minimum(.85 * benefits, half_taxed + .85 * np.maximum(combined - second, 0))


def federal_income_tax(
    pretax: np.ndarray, gains: np.ndarray, benefits: np.ndarray, age: np.ndarray, joint: bool,
    year: np.ndarray | int = TAX_YEAR, threshold_scale: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return federal income tax and the Social Security benefits included in income.

    Uses the standard deduction. Long-term gains are taxed on top of other income.
    """
    taxed_benefits = taxable_benefits(pretax + gains, benefits, joint, threshold_scale)
    income = pretax + gains + taxed_benefits
    deduction = FEDERAL_DEDUCTION[joint] + (age >= 65) * FEDERAL_AGE_65_DEDUCTION[joint] + _senior_bonus(income, age, year, joint)
    taxable = np.maximum(income - deduction, 0)
    ordinary = np.maximum(taxable - gains, 0)
    gains_brackets = FEDERAL_GAINS_BRACKETS[joint]
    gains_tax = _progressive_tax(taxable, gains_brackets) - _progressive_tax(ordinary, gains_brackets)
    return _progressive_tax(ordinary, FEDERAL_BRACKETS[joint]) + gains_tax, taxed_benefits


def state_income_tax(
    state: str, pretax: np.ndarray, gains: np.ndarray, benefits: np.ndarray, taxed_benefits: np.ndarray,
    federal_tax: np.ndarray, age: np.ndarray, joint: bool, year: np.ndarray | int = TAX_YEAR,
) -> np.ndarray:
    """Return state income tax, before any county or city tax.

    taxed_benefits and federal_tax are the two results of federal_income_tax.
    """
    rules = STATES[state]
    if rules.brackets is None:
        return np.zeros_like(federal_tax)
    federal_income = pretax + gains + taxed_benefits
    state_gains = gains * rules.gains_taxed
    income = pretax + state_gains + taxed_benefits * _by_income(rules.benefits_taxed, joint, federal_income, federal_income)

    exclusion = np.zeros_like(federal_income)
    for from_age, *amounts in rules.exclusion:
        exclusion = np.where(age >= from_age, amounts[joint], exclusion)
    if rules.exclusion_less_benefits:
        used = benefits if rules.exclusion_less_benefits == "received" else taxed_benefits
        exclusion = np.maximum(exclusion - used, 0)
    excludable = pretax + state_gains if rules.exclusion_covers_gains else pretax
    income = income - np.minimum(exclusion, excludable) * _by_income(rules.exclusion_share, joint, federal_income, income)

    senior = age >= 65
    deduction = _by_income(rules.deduction, joint, federal_income, income) + senior * rules.age_65_deduction[joint]
    if rules.senior_bonus:
        deduction = deduction + _senior_bonus(federal_income, age, year, joint)
    deduction = deduction + np.minimum(federal_tax, _by_income(rules.federal_tax_deduction, joint, federal_income, income))
    credit = (rules.credit[joint] + senior * rules.age_65_credit[joint]) * _by_income(rules.credit_share, joint, federal_income, income)
    tax = np.maximum(_progressive_tax(np.maximum(income - deduction, 0), rules.brackets[joint]) - credit, 0)
    return np.minimum(tax, federal_tax) if rules.capped_at_federal_tax else tax


def withdrawals_with_tax(
    income_needed: np.ndarray, benefits: np.ndarray, age: np.ndarray, year: np.ndarray, profile: TaxProfile, threshold_scale: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find each year's withdrawal that leaves income_needed after income tax.

    Returns the withdrawals, federal tax, and state tax. A larger withdrawal raises the
    tax and more tax raises the withdrawal, so this starts from no tax and repeats until
    the amounts settle. Benefits beyond what is needed are treated as spent.
    """
    withdrawal = np.maximum(income_needed - benefits, 0.0)
    for _ in range(200):
        pretax, gains = withdrawal * profile.pretax_share, withdrawal * profile.gain_share
        federal, taxed_benefits = federal_income_tax(pretax, gains, benefits, age, profile.joint, year, threshold_scale)
        if profile.state is None:
            state = np.zeros_like(federal)
        else:
            state = state_income_tax(profile.state, pretax, gains, benefits, taxed_benefits, federal, age, profile.joint, year)
        previous, withdrawal = withdrawal, np.maximum(income_needed + federal + state - benefits, 0.0)
        if np.abs(withdrawal - previous).max() < .005:
            break
    return withdrawal, federal, state
