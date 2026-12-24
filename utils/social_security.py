"""Social Security claiming-age rules for retired workers, independent of Streamlit.

Source: https://www.ssa.gov/oact/quickcalc/early_late.html
"""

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
