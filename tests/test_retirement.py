import numpy as np
import pytest

from utils.income_tax import TaxProfile
from utils.retirement import (
    RetirementPlan, balances_by_age, earliest_age, in_future_dollars, income_schedule, market_scenarios, retirement_chances,
)


def plan(**changes):
    values = dict(current_age=40, end_age=95, savings=300_000, monthly_saving=2_500, income_needed=80_000, legacy=100_000,
                  annual_benefit=32_000, benefit_age=67, start_year=2026)
    return RetirementPlan(**{**values, **changes})


def works_when_retiring_at(setup, growth, age):
    """Independent check: play one retirement age forward and see whether savings ever run out."""
    withdrawals = income_schedule(setup)["Withdrawal"]
    balance = np.full(growth.shape[1], float(setup.savings))
    solvent = np.ones(growth.shape[1], dtype=bool)
    for month, factor in enumerate(growth):
        current_age = setup.current_age + month // 12
        balance = balance * factor + (setup.monthly_saving if current_age < age else -withdrawals[current_age] / 12)
        solvent &= balance >= 0
    return solvent & (balance >= setup.legacy)


@pytest.mark.parametrize("setup", [
    plan(), plan(taxes=TaxProfile("GA", True)), plan(current_age=60, savings=1_200_000, monthly_saving=0, legacy=0),
    plan(current_age=70, end_age=75, savings=50_000, income_needed=30_000, legacy=0, benefit_age=70),
])
def test_one_pass_solution_matches_playing_every_age_forward(setup):
    growth = market_scenarios(setup, scenarios=400)
    expected = [works_when_retiring_at(setup, growth, age).mean() for age in setup.ages]
    np.testing.assert_allclose(retirement_chances(setup, growth), expected)


def test_steady_returns_match_the_annuity_formula():
    monthly = (1.06 / 1.03) ** (1 / 12)
    enough = (60_000 / 12) * (1 - monthly ** -360) / (monthly - 1) + 50_000 * monthly ** -360
    for savings, chance in [(enough * 1.0001, 1), (enough * .9999, 0)]:
        setup = plan(current_age=65, savings=savings, monthly_saving=0, income_needed=60_000, legacy=50_000, annual_benefit=0, volatility=0)
        assert retirement_chances(setup, market_scenarios(setup, scenarios=1))[65] == chance


def test_scenarios_reproduce_the_requested_return_volatility_and_seed():
    setup = plan(annual_return=.0815, inflation=.03, volatility=.12)  # 5% after inflation.
    growth = market_scenarios(setup)
    assert growth.shape == (55 * 12, 5_000)
    assert np.exp(np.log(growth).mean() * 12) - 1 == pytest.approx(.05, abs=.001)
    assert np.log(growth).std() * np.sqrt(12) == pytest.approx(.12, abs=.001)
    np.testing.assert_array_equal(growth, market_scenarios(setup))
    assert not np.array_equal(growth, market_scenarios(setup, seed=1))


def test_chance_never_falls_when_working_longer():
    setup = plan(taxes=TaxProfile("CA"))
    assert (retirement_chances(setup, market_scenarios(setup)).diff().dropna() >= 0).all()


def test_earliest_age_moves_in_the_expected_direction():
    def age(**changes):
        setup = plan(**changes)
        return earliest_age(retirement_chances(setup, market_scenarios(setup)), .9)

    base = age()
    assert 60 <= base <= 68
    assert age(savings=600_000) < base and age(monthly_saving=5_000) < base
    assert age(income_needed=100_000) > base and age(annual_benefit=0) > base
    assert age(taxes=TaxProfile()) > base
    assert age(annual_return=.07) < base < age(inflation=.04)
    assert age(taxes=TaxProfile("CA")) >= age(taxes=TaxProfile("TX")) == age(taxes=TaxProfile())


def test_earliest_age_needs_the_chosen_confidence():
    setup = plan()
    chances = retirement_chances(setup, market_scenarios(setup))
    age = earliest_age(chances, .9)
    assert chances[age] >= .9 > chances[age - 1]
    assert earliest_age(chances, .5) < age
    assert earliest_age(chances * 0, .9) is None


def test_income_schedule_covers_needs_after_tax_and_benefits():
    schedule = income_schedule(plan(taxes=TaxProfile("GA", True)))
    left = schedule["Withdrawal"] + schedule["Social Security"] - schedule["Federal income tax"] - schedule["State income tax"]
    np.testing.assert_allclose(left, 80_000, atol=.01)
    assert schedule.index[0] == 40 and schedule.index[-1] == 94
    assert (schedule.loc[:66, "Social Security"] == 0).all() and (schedule.loc[67:, "Social Security"] == 32_000).all()
    assert schedule.loc[67, "Withdrawal"] < schedule.loc[66, "Withdrawal"]


def test_without_tax_estimate_the_withdrawal_is_need_less_benefits():
    schedule = income_schedule(plan(annual_benefit=90_000))
    assert schedule.loc[66, "Withdrawal"] == 80_000 and schedule.loc[67, "Withdrawal"] == 0
    assert (schedule[["Federal income tax", "State income tax"]] == 0).all(axis=None)


def test_balances_agree_with_the_chance_of_success():
    setup = plan(legacy=0)
    growth = market_scenarios(setup)
    chances = retirement_chances(setup, growth)
    age = earliest_age(chances, .9)
    balances = balances_by_age(setup, growth, age)
    assert list(balances.index) == list(range(40, 96))
    assert (balances.loc[40] == 300_000).all()
    assert (balances.iloc[:, :5].diff(axis=1).iloc[:, 1:] >= 0).all(axis=None)
    assert balances.loc[95, "10th percentile"] >= 0 and balances.loc[95, "Median"] > 0
    too_early = balances_by_age(setup, growth, 50)
    assert too_early.loc[95, "Median"] == 0 and (too_early >= 0).all(axis=None)


@pytest.mark.parametrize("confidence", [.5, .75, .9, .99])
def test_savings_at_the_confidence_level_keep_the_legacy_only_from_the_earliest_age(confidence):
    setup = plan(savings=600_000)
    growth = market_scenarios(setup)
    age = earliest_age(retirement_chances(setup, growth), confidence)
    too_early, in_time = (balances_by_age(setup, growth, retire, confidence)[f"Savings, {confidence:.0%} confidence"].iloc[-1] for retire in (age - 1, age))
    assert too_early < setup.legacy <= in_time


def test_future_dollars_match_playing_the_plan_with_rising_prices():
    setup = plan(volatility=0)
    today = income_schedule(setup)
    future = in_future_dollars(today, setup)
    assert future.loc[40, "Income needed"] == 80_000 and future.loc[70, "Income needed"] == pytest.approx(80_000 * 1.03 ** 30)
    assert future.loc[70, "Social Security"] == pytest.approx(32_000 * 1.03 ** 30)
    balance = 300_000.0
    expected = [balance]
    for month in range(55 * 12):
        age, prices = 40 + month // 12, 1.03 ** ((month + 1) / 12)
        balance = balance * 1.06 ** (1 / 12) + prices * (2_500 if age < 66 else -today.loc[age, "Withdrawal"] / 12)
        if month % 12 == 11:
            expected.append(balance)
    balances = in_future_dollars(balances_by_age(setup, market_scenarios(setup, scenarios=1), 66), setup)
    assert min(expected) > 0
    np.testing.assert_allclose(balances["Median"], expected)


@pytest.mark.parametrize("changes, message", [
    ({"end_age": 40}, "Your plan must end"), ({"end_age": 111}, "Your plan must end"), ({"savings": -1}, "Savings"),
    ({"income_needed": float("nan")}, "Annual income"), ({"legacy": -5}, "leave behind"), ({"volatility": 2}, "volatility"), ({"inflation": -.01}, "Inflation"),
])
def test_invalid_plans_are_rejected(changes, message):
    with pytest.raises(ValueError, match=message):
        plan(**changes)
