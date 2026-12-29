import pytest

from utils.social_security import Claim, claiming_factor, full_retirement_months, household_benefits, spousal_factor


@pytest.mark.parametrize("birth_year, months", [(1950, 792), (1954, 792), (1955, 794), (1957, 798), (1959, 802), (1960, 804), (1990, 804)])
def test_full_retirement_age_rises_from_66_to_67(birth_year, months):
    assert full_retirement_months(birth_year) == months


@pytest.mark.parametrize("claim_age, factor", [
    (62, .70), (63, .75), (64, .80), (65, .8667), (66, .9333), (67, 1), (68, 1.08), (69, 1.16), (70, 1.24),
])
def test_claiming_factors_match_published_table_for_full_retirement_at_67(claim_age, factor):
    assert claiming_factor(claim_age, 1985) == pytest.approx(factor, abs=5e-5)


def test_claiming_factors_for_full_retirement_at_66():
    assert claiming_factor(62, 1954) == pytest.approx(.75)
    assert claiming_factor(70, 1954) == pytest.approx(1.32)


@pytest.mark.parametrize("claim_age", [61, 71])
def test_claiming_age_outside_62_to_70_is_rejected(claim_age):
    with pytest.raises(ValueError, match="between 62 and 70"):
        claiming_factor(claim_age, 1985)


@pytest.mark.parametrize("start_age, factor", [(62, .65), (63, .70), (64, .75), (65, .8333), (66, .9167), (67, 1), (70, 1)])
def test_spousal_benefits_shrink_when_early_and_get_no_credit_for_waiting(start_age, factor):
    assert spousal_factor(start_age, 1985) == pytest.approx(factor, abs=5e-5)


@pytest.mark.parametrize("claims, expected", [
    # Both the same age and claiming at 70: only the worker's own 3,000 grows by 24%.
    (((1960, 3_000, 70), (1960, 0, 70)), [(70, 3_720), (70, 0), (70, 1_500)]),
    (((1960, 3_000, 62), (1960, 0, 62)), [(62, 2_100), (62, 0), (62, 975)]),
    # The lower earner takes 70% of their own 1,000 at 62. The top-up to half of 3,000 starts, unreduced, when the higher earner claims.
    (((1964, 3_000, 70), (1967, 1_000, 62)), [(70, 3_720), (65, 700), (70, 500)]),
    (((1967, 1_000, 62), (1964, 3_000, 70)), [(62, 700), (67, 3_720), (67, 500)]),
    # Credits for waiting come off the spousal part: 1,400 becomes 1,736, which is already more than half of 3,000.
    (((1964, 3_000, 67), (1964, 1_400, 70)), [(67, 3_000), (70, 1_736), (70, 0)]),
    (((1964, 3_000, 67), (1964, 1_400, 67)), [(67, 3_000), (67, 1_400), (67, 100)]),
    (((1964, 3_000, 70),), [(70, 3_720)]),
])
def test_household_benefits_follow_each_persons_claim(claims, expected):
    benefits = household_benefits([Claim(*claim) for claim in claims])
    assert [age for age, _ in benefits] == [age for age, _ in expected]
    assert [amount for _, amount in benefits] == pytest.approx([amount for _, amount in expected])
