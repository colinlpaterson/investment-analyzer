import pytest

from utils.social_security import claiming_factor, full_retirement_months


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
