"""Social Security claiming rules for retired workers and their spouses, independent of Streamlit.

Sources: https://www.ssa.gov/oact/quickcalc/early_late.html (own benefits),
https://www.ssa.gov/oact/quickcalc/spouse.html (spousal benefits), and
https://secure.ssa.gov/poms.nsf/lnx/0300615694 (people due both).
"""

from collections.abc import Sequence
from dataclasses import dataclass


EARLIEST_CLAIM_AGE = 62
LATEST_CLAIM_AGE = 70


def full_retirement_months(birth_year: int) -> int:
    """Return full retirement age in months: 66 for births up to 1954, rising to 67 from 1960."""
    return 66 * 12 + 2 * min(max(birth_year - 1954, 0), 6)


def claiming_factor(claim_age: int, birth_year: int) -> float:
    """Return the benefit at claim_age as a share of the full-retirement-age benefit.

    Claiming early costs 5/9% a month for the first 36 months and 5/12% a month beyond
    that. Waiting adds 2/3% a month until age 70.
    """
    if not EARLIEST_CLAIM_AGE <= claim_age <= LATEST_CLAIM_AGE:
        raise ValueError(f"Social Security claiming age must be between {EARLIEST_CLAIM_AGE} and {LATEST_CLAIM_AGE}.")
    months = claim_age * 12 - full_retirement_months(birth_year)
    if months >= 0:
        return 1 + months * 2 / 300
    early = -months
    return 1 - min(early, 36) * 5 / 900 - max(early - 36, 0) * 5 / 1200


def spousal_factor(start_age: int, birth_year: int) -> float:
    """Return the share of a spousal benefit paid when it starts at start_age.

    Starting early costs 25/36% a month for the first 36 months and 5/12% a month beyond
    that. Waiting past full retirement age adds nothing.
    """
    early = max(full_retirement_months(birth_year) - start_age * 12, 0)
    return 1 - min(early, 36) * 25 / 3600 - max(early - 36, 0) * 5 / 1200


@dataclass(frozen=True)
class Claim:
    """One person's benefit from their own work and the age they start it."""

    birth_year: int
    full_benefit: float  # At full retirement age.
    claim_age: int

    @property
    def benefit(self) -> float:
        return self.full_benefit * claiming_factor(self.claim_age, self.birth_year)

    @property
    def start_year(self) -> int:
        return self.birth_year + self.claim_age


def spousal_benefit(claim: Claim, spouse: Claim) -> float:
    """Return what someone is paid on their spouse's record, on top of their own benefit.

    It makes up the difference between their own benefit and half of the spouse's, both at
    full retirement age, and starts once both have claimed. Credits for waiting are never
    added to it, and any on the person's own benefit come off it.
    """
    start_age = max(claim.start_year, spouse.start_year) - claim.birth_year
    return max(spouse.full_benefit / 2 - max(claim.full_benefit, claim.benefit), 0) * spousal_factor(start_age, claim.birth_year)


def household_benefits(claims: Sequence[Claim]) -> list[tuple[int, float]]:
    """Return each person's own benefit, then a couple's spousal benefit, as (start, amount).

    Starts are given as the first person's age at the time.
    """
    benefits = [(claim.start_year, claim.benefit) for claim in claims]
    if len(claims) == 2:
        first, second = claims
        benefits.append((max(first.start_year, second.start_year), spousal_benefit(first, second) + spousal_benefit(second, first)))
    return [(year - claims[0].birth_year, amount) for year, amount in benefits]
