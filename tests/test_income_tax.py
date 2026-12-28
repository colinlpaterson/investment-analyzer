import numpy as np
import pytest

from utils.income_tax import TaxProfile, federal_income_tax, state_income_tax, taxable_benefits, withdrawals_with_tax
from utils.tax_tables import FEDERAL_BRACKETS, FEDERAL_GAINS_BRACKETS, STATES, ByIncome


NO_INCOME_TAX = {"AK", "FL", "NV", "NH", "SD", "TN", "TX", "WA", "WY"}

# (joint, age, pre-tax withdrawal, Social Security, long-term gains), then 2026 tax for each from
# PolicyEngine-US 2.273.0 with 401(k) withdrawals and no Medicare premiums or marketplace credits.
# DC is worked out by hand from its October 2026 notice, whose senior deduction that release leaves out.
HOUSEHOLDS = [(False, 60, 60_000, 0, 0), (False, 67, 50_000, 24_000, 0), (True, 67, 80_000, 48_000, 0), (True, 63, 40_000, 0, 40_000)]
FEDERAL_TAX = (5_020, 5_302, 8_300, 780)
STATE_TAX = {
    "AK": (0, 0, 0, 0), "AL": (2509, 1695, 2505, 3481), "AR": (1496, 1097, 1454, 686), "AZ": (1098, 645, 790, 945),
    "CA": (1573, 815, 781, 1097), "CO": (1052, 979, 1113, 343), "CT": (0, 0, 2466, 208), "DC": (2525, 1417, 1682, 2600),
    "DE": (1849, 1156, 1224, 1484), "FL": (0, 0, 0, 0), "GA": (2246, 0, 0, 0), "HI": (2756, 1942, 2495, 2651), "IA": (0, 0, 0, 216),
    "ID": (1921, 964, 901, 1712), "IL": (0, 0, 0, 1690), "IN": (1740, 1416, 2242, 2301), "KS": (2548, 1943, 2729, 2807),
    "KY": (894, 504, 307, 1165), "LA": (1415, 745, 890, 1630), "MA": (2780, 2245, 3490, 3560), "MD": (2484, 173, 0, 3061),
    "ME": (0, 68, 0, 0), "MI": (0, 0, 0, 1198), "MN": (2557, 1749, 3268, 2653), "MO": (1847, 1279, 1711, 18), "MS": (0, 0, 0, 136),
    "MT": (2063, 1901, 2899, 1567), "NC": (1885, 1486, 2175, 2175), "ND": (0, 0, 0, 0), "NE": (1850, 1302, 1726, 780),
    "NH": (0, 0, 0, 0), "NJ": (1767, 0, 0, 0), "NM": (1654, 1095, 1502, 1537), "NV": (0, 0, 0, 0), "NY": (1563, 1023, 971, 971),
    "OH": (1007, 682, 1375, 1423), "OK": (1704, 1254, 1609, 1609), "OR": (3974, 2969, 4426, 5258), "PA": (0, 0, 0, 1228),
    "RI": (1633, 0, 0, 1766), "SC": (1506, 563, 655, 525), "SD": (0, 0, 0, 0), "TN": (0, 0, 0, 0), "TX": (0, 0, 0, 0),
    "UT": (2241, 2218, 3284, 2182), "VA": (2636, 1325, 1787, 2972), "VT": (1566, 2037, 3299, 1625), "WA": (0, 0, 0, 0),
    "WI": (2071, 414, 171, 1953), "WV": (1866, 1444, 2683, 2683), "WY": (0, 0, 0, 0),
}


def years(*values):
    return [np.array([float(value)]) for value in values]


def taxes(state, joint, age, pretax, benefits, gains):
    pretax, benefits, gains, age = years(pretax, benefits, gains, age)
    federal, taxed_benefits = federal_income_tax(pretax, gains, benefits, age, joint)
    return federal[0], state_income_tax(state, pretax, gains, benefits, taxed_benefits, federal, age, joint)[0]


@pytest.mark.parametrize("household, expected", list(zip(HOUSEHOLDS, FEDERAL_TAX)))
def test_federal_tax_matches_reference_calculator(household, expected):
    assert taxes("TX", *household)[0] == pytest.approx(expected, abs=1)


@pytest.mark.parametrize("state", STATES)
def test_state_tax_is_within_half_a_percent_of_income_of_reference_calculator(state):
    for household, expected in zip(HOUSEHOLDS, STATE_TAX[state]):
        assert taxes(state, *household)[1] == pytest.approx(expected, abs=.005 * sum(household[2:])), household


def test_every_state_and_dc_is_covered_with_ordered_tables():
    assert len(STATES) == 51 and set(STATES) == set(STATE_TAX)
    assert {code for code, rules in STATES.items() if rules.brackets is None} == NO_INCOME_TAX
    for brackets in (*FEDERAL_BRACKETS, *FEDERAL_GAINS_BRACKETS, *(table for rules in STATES.values() if rules.brackets for table in rules.brackets)):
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


def test_benefits_above_the_income_needed_require_no_withdrawal():
    withdrawal, federal, state = withdrawals_with_tax(*years(20_000, 45_000, 70, 2026), TaxProfile("GA"))
    assert withdrawal[0] == federal[0] == state[0] == 0


@pytest.mark.parametrize("changes", [{"state": "PR"}, {"pretax_share": 1.2}, {"pretax_share": .7, "gain_share": .4}])
def test_invalid_tax_profiles_are_rejected(changes):
    with pytest.raises(ValueError):
        TaxProfile(**changes)
