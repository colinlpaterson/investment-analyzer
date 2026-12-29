from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils.income_tax import TaxProfile, federal_income_tax, state_income_tax, taxable_benefits, withdrawals_with_tax
from utils.tax_tables import FEDERAL_BRACKETS, FEDERAL_GAINS_BRACKETS, STATES, ByIncome


NO_INCOME_TAX = {"AK", "FL", "NV", "NH", "SD", "TN", "TX", "WA", "WY"}
REFERENCE = pd.read_csv(Path(__file__).with_name("tax_reference.csv"))  # Another calculator's results, saved by make_tax_reference.py.
INCOME = REFERENCE[["pretax", "benefits", "gains"]].sum(axis=1)


def years(*values):
    return [np.array([float(value)]) for value in values]


def taxes(state, joint, age, pretax, benefits, gains, ira=0, **later):
    """Return one household's federal and state tax. age is a pair for spouses of different ages."""
    pretax, benefits, gains, ira = years(pretax, benefits, gains, ira)
    age = np.reshape(age, (-1, 1))
    federal, taxed_benefits = federal_income_tax(pretax, gains, benefits, age, joint, **later)
    return federal[0], state_income_tax(state, pretax, gains, benefits, taxed_benefits, federal, age, joint, ira=ira, **later)[0]


@pytest.fixture(scope="module")
def estimates():
    """The app's federal tax and every state's tax for each household in the reference."""
    results = []
    for couple, homes in REFERENCE.groupby(REFERENCE["spouse_age"] > 0):
        joint = bool(couple)
        pretax, ira, benefits, gains = homes[["pretax", "ira", "benefits", "gains"]].to_numpy(float).T
        ages = homes[["age", "spouse_age"]].to_numpy().T[:1 + joint]
        federal, taxed_benefits = federal_income_tax(pretax, gains, benefits, ages, joint)
        states = {state: state_income_tax(state, pretax, gains, benefits, taxed_benefits, federal, ages, joint, ira=ira) for state in STATES}
        results.append(pd.DataFrame({"federal": federal, **states}, index=homes.index))
    return pd.concat(results).sort_index()


def test_federal_tax_matches_reference_calculator(estimates):
    # The reference includes the 3.8% net investment income tax, which the app leaves out.
    over = np.maximum(INCOME - np.where(REFERENCE["spouse_age"] > 0, 250_000, 200_000), 0)
    np.testing.assert_allclose(estimates["federal"] + .038 * np.minimum(REFERENCE["gains"], over), REFERENCE["federal"], atol=1)


def test_state_tax_is_within_half_a_percent_of_income_of_reference_calculator(estimates):
    """The README quotes this result."""
    error = (estimates[list(STATES)] - REFERENCE[list(STATES)]).div(INCOME, axis=0).abs()
    # Cases in which the app follows another rule on purpose. The next test covers them.
    ages = REFERENCE[["age", "spouse_age"]]
    youngest, oldest = ages.where(ages > 0).min(axis=1), ages.max(axis=1)
    for state, different in {"DC": oldest >= 65, "MI": youngest < 59.5, "RI": (oldest >= 62) & (youngest < 67)}.items():
        error.loc[different, state] = np.nan
    compared = error.to_numpy()[error.notna()]
    assert len(compared) > 14_000 and (compared <= .005).mean() > .99 and compared.max() < .025
    assert ((error <= .005).sum() / error.count() > .9).all()


def test_rules_that_differ_from_the_reference_calculator_on_purpose():
    # DC's October 2026 notice allows the federal deduction of 6,000 for each person aged 65 or over.
    assert taxes("DC", False, 67, 50_000, 24_000, 0)[1] == pytest.approx(.04 * 10_000 + .06 * (50_000 - 15_000 - 2_050 - 6_000 - 10_000))
    assert taxes("DC", True, 67, 80_000, 48_000, 0)[1] == pytest.approx(.04 * 20_000 + .06 * (80_000 - 30_000 - 3_300 - 12_000 - 20_000))
    # Michigan taxes 401(k) withdrawals before age 59½.
    assert taxes("MI", False, 57, 50_000, 0, 0)[1] == pytest.approx(.0425 * (50_000 - 5_900))
    # Rhode Island's exclusion starts at full retirement age. Social Security is untaxed at any age, as its law has it from 2027.
    assert taxes("RI", False, 66, 50_000, 24_000, 0)[1] == pytest.approx(.0375 * (50_000 - 16_450)) and taxes("RI", False, 67, 50_000, 24_000, 0)[1] == 0


@pytest.mark.parametrize("state, workplace_plan, half_ira, all_ira", [
    ("MD", 173, 173, 961.50),  # The exclusion is 40,600 less 24,000 of Social Security, so 25,000 from a 401(k) still uses all of it.
    ("RI", 0, .0375 * (25_000 - 16_450), .0375 * (50_000 - 16_450)),
    ("GA", 0, 0, 0),
])
def test_maryland_and_rhode_island_exclude_workplace_plans_but_not_iras(state, workplace_plan, half_ira, all_ira):
    estimates = [taxes(state, False, 67, 50_000, 24_000, 0, ira)[1] for ira in (0, 25_000, 50_000)]
    assert estimates == pytest.approx([workplace_plan, half_ira, all_ira])


def test_arkansas_excludes_iras_only_from_age_59_and_a_half():
    before, after = ([taxes("AR", False, age, 50_000, 0, 0, ira)[1] for ira in (0, 50_000)] for age in (57, 60))
    assert before[1] - before[0] == pytest.approx(.037 * 6_000) and after[0] == after[1] == before[0]


@pytest.mark.parametrize("pretax, gains, expected", [
    (1_000_000, 0, 0), (0, 290_000, 0), (500_000, 400_000, .07 * 110_000), (0, 1_500_000, .07 * 1_000_000 + .099 * 210_000),
])
def test_washington_taxes_only_large_long_term_gains(pretax, gains, expected):
    assert taxes("WA", False, 60, pretax, 0, gains)[1] == taxes("WA", True, 60, pretax, 0, gains)[1] == pytest.approx(expected)


def test_spouses_of_different_ages_are_treated_separately():
    younger, mixed = (taxes("GA", True, ages, 100_000, 0, 0) for ages in ((61, 61), (66, 61)))
    assert younger[0] - mixed[0] == pytest.approx(.12 * (1_650 + 6_000))  # One spouse's deductions from age 65.
    assert younger[1] == pytest.approx(.0499 * (100_000 - 30_000)) and mixed[1] == pytest.approx(.0499 * (50_000 - 30_000))


def test_every_state_and_dc_is_covered_with_ordered_tables():
    assert len(STATES) == 51 and set(STATES) == set(REFERENCE.columns[7:])
    assert {code for code, rules in STATES.items() if rules.brackets is None} == NO_INCOME_TAX
    tables = [table for rules in STATES.values() for table in (rules.brackets or (rules.gains_brackets,))]
    for brackets in (*FEDERAL_BRACKETS, *FEDERAL_GAINS_BRACKETS, *tables):
        starts, rates = zip(*brackets)
        assert starts[0] == 0 and list(starts) == sorted(set(starts)) and all(0 <= rate < .4 for rate in rates)
    for code, rules in STATES.items():
        for rule in vars(rules).values():
            for points in (rule.single, rule.joint) if isinstance(rule, ByIncome) else ():
                assert list(points) == sorted(points), code
        assert list(rules.exclusion) == sorted(rules.exclusion), code


@pytest.mark.parametrize("other_income, benefits, joint, expected", [
    (28_990, 5_980, False, 2_990), (40_500, 10_000, True, 6_275),  # Worked examples in IRS Publication 915.
    (10_000, 24_000, False, 0), (100_000, 40_000, True, 34_000),
])
def test_taxable_social_security(other_income, benefits, joint, expected):
    assert taxable_benefits(*years(other_income, benefits), joint)[0] == pytest.approx(expected)


def test_inflation_makes_more_social_security_taxable():
    assert taxable_benefits(*years(20_000, 30_000), False, .6)[0] > taxable_benefits(*years(20_000, 30_000), False)[0]


def test_long_term_gains_use_their_own_rates_above_other_income():
    assert taxes("TX", False, 50, 0, 0, 60_000)[0] == 0
    # 60,000 ordinary less the 16,100 deduction leaves 5,550 of the 0% gains band.
    assert taxes("TX", False, 50, 60_000, 0, 20_000)[0] == pytest.approx(5_020 + .15 * (20_000 - 5_550))


def test_temporary_senior_deduction_ends_after_2028():
    amounts = years(60_000, 0, 0, 67)
    assert federal_income_tax(*amounts, False, 2029)[0][0] - federal_income_tax(*amounts, False, 2028)[0][0] == pytest.approx(.12 * 6_000)


def test_inflation_erodes_the_temporary_senior_deduction():
    # When a dollar is worth 90 cents, 90,000 today is 100,000. That cuts the 6,000 deduction by 6% of the 25,000 above 75,000, to 4,500 or 4,050 in today's dollars.
    now, later = (taxes("CO", False, 67, 90_000, 0, 0, year=2028, dollar_value=value) for value in (1, .9))
    lost = (6_000 - .06 * 15_000) - 4_050
    assert later[0] - now[0] == pytest.approx(.22 * lost) and later[1] - now[1] == pytest.approx(.044 * lost)


@pytest.mark.parametrize("state", [None, "CA", "CO", "CT", "NJ", "MD", "OR", "UT"])
@pytest.mark.parametrize("mix", [(1, 0), (.5, .2), (0, 0)])
def test_withdrawals_leave_the_income_needed_after_tax(state, mix):
    age = np.arange(50, 95)
    benefits = np.where(age >= 67, 40_000.0, 0.0)
    for needed in (30_000.0, 95_000.0, 400_000.0):
        withdrawal, federal, local = withdrawals_with_tax(np.full(45, needed), benefits, age, 2027 + np.arange(45), TaxProfile(state, True, *mix), .975 ** np.arange(45))
        left = withdrawal + benefits - federal - local
        np.testing.assert_allclose(left[withdrawal > 0], needed, atol=.02)
        assert (left >= needed - .02).all()
        assert (federal + local == 0).all() if mix == (0, 0) and needed < 95_000 else (local >= 0).all()


def test_withdrawals_use_the_ira_share_and_the_spouses_age():
    withdrawal, federal, state = withdrawals_with_tax(*years(90_000, 20_000, 68, 2026), TaxProfile("MD", True, ira_share=.75, spouse_age_gap=-6))
    expected = taxes("MD", True, (68, 62), withdrawal[0], 20_000, 0, ira=.75 * withdrawal[0])
    assert (federal[0], state[0]) == pytest.approx(expected, abs=.01)
    assert state[0] > withdrawals_with_tax(*years(90_000, 20_000, 68, 2026), TaxProfile("MD", True, spouse_age_gap=-6))[2][0]


def test_benefits_above_the_income_needed_require_no_withdrawal():
    withdrawal, federal, state = withdrawals_with_tax(*years(20_000, 45_000, 70, 2026), TaxProfile("GA"))
    assert withdrawal[0] == federal[0] == state[0] == 0


@pytest.mark.parametrize("changes", [{"state": "PR"}, {"pretax_share": 1.2}, {"pretax_share": .7, "gain_share": .4}, {"pretax_share": .4, "ira_share": .5}])
def test_invalid_tax_profiles_are_rejected(changes):
    with pytest.raises(ValueError):
        TaxProfile(**changes)
