"""Federal and state income-tax rules for one tax year, reduced to what affects retirees.

No official data feed exists for these figures, so they are kept here and need a yearly
review: update TAX_YEAR and the amounts together, then run the tests. utils/income_tax.py
applies them.

Conventions: amounts are dollars a year and rates are fractions. Pairs are (single,
married filing jointly). Joint amounts that start at an age are for two spouses who have
reached it, and one gets half. Brackets are (income from, marginal rate).

Sources: IRS Revenue Procedure 2025-32 (federal amounts), 26 U.S.C. 86 (taxation of
Social Security), and Public Law 119-21 (2025-2028 senior deduction). State amounts come
from state law and forms as recorded in the PolicyEngine-US 2.273.0 parameter files, except
that Arkansas, DC, and Maine follow what their tax agencies had published by December 2026.
Three 2026 amounts were not published by then and are 2025 amounts raised by inflation:
Idaho's first bracket, Maryland's joint standard deduction, and the incomes over which
Maine's pension exclusion phases out.
"""

from dataclasses import dataclass


TAX_YEAR = 2026

Pair = tuple[float, float]
Points = tuple[tuple[float, float], ...]
NO_LIMIT = float("inf")


@dataclass(frozen=True)
class ByIncome:
    """An amount or share that changes with income, in straight lines between (income, value) points.

    Income is federal adjusted gross income, or the state's own income (which leaves out
    exempt Social Security and exclusions already taken) when state_income is True.
    """

    single: Points
    joint: Points
    state_income: bool = False


@dataclass(frozen=True)
class StateTax:
    """One state's rules. The defaults describe a state without an income tax.

    deduction: standard deduction plus personal exemptions.
    age_65_deduction, age_65_credit: added from age 65.
    senior_bonus: the state also allows the temporary federal senior deduction.
    exclusion: (from age, single, joint) of pre-tax withdrawals left untaxed.
    exclusion_covers_gains_from: age from which the exclusion also applies to long-term gains.
    exclusion_covers_iras_from: age from which the exclusion applies to traditional IRAs.
    exclusion_share: share of that exclusion still available.
    exclusion_less_benefits: Social Security that uses up the exclusion: "received" or "taxable".
    benefits_taxed: share of federally taxable Social Security that the state taxes.
    gains_taxed: share of long-term capital gains that the state taxes.
    gains_brackets: tax on long-term capital gains in a state without an income tax.
    federal_tax_deduction: most federal income tax that can be deducted.
    capped_at_federal_tax: the state's tax cannot exceed federal income tax.
    note: a limitation worth showing beside the estimate.
    """

    name: str
    brackets: tuple[Points, Points] | None = None
    deduction: Pair | ByIncome = (0, 0)
    age_65_deduction: Pair = (0, 0)
    senior_bonus: bool = False
    credit: Pair = (0, 0)
    age_65_credit: Pair = (0, 0)
    credit_share: Pair | ByIncome = (1, 1)
    exclusion: tuple[tuple[float, float, float], ...] = ()
    exclusion_covers_gains_from: float = NO_LIMIT
    exclusion_covers_iras_from: float = 0
    exclusion_share: Pair | ByIncome = (1, 1)
    exclusion_less_benefits: str = ""
    benefits_taxed: Pair | ByIncome = (0, 0)
    gains_taxed: float = 1.0
    gains_brackets: Points = ((0, 0),)
    federal_tax_deduction: Pair | ByIncome = (0, 0)
    capped_at_federal_tax: bool = False
    note: str = ""


def _flat(rate: float) -> tuple[Points, Points]:
    return ((0, rate),), ((0, rate),)


def _same(*brackets: tuple[float, float]) -> tuple[Points, Points]:
    return brackets, brackets


def _doubled(*brackets: tuple[float, float]) -> tuple[Points, Points]:
    """Double the brackets for couples, where each spouse is taxed separately or the law doubles them."""
    return brackets, tuple((2 * start, rate) for start, rate in brackets)


# --- Federal ---------------------------------------------------------------------
FEDERAL_BRACKETS: tuple[Points, Points] = (
    ((0, .10), (12_400, .12), (50_400, .22), (105_700, .24), (201_775, .32), (256_225, .35), (640_600, .37)),
    ((0, .10), (24_800, .12), (100_800, .22), (211_400, .24), (403_550, .32), (512_450, .35), (768_700, .37)),
)
FEDERAL_GAINS_BRACKETS: tuple[Points, Points] = (
    ((0, 0), (49_450, .15), (545_500, .20)),
    ((0, 0), (98_900, .15), (613_700, .20)),
)
FEDERAL_DEDUCTION: Pair = (16_100, 32_200)
FEDERAL_AGE_65_DEDUCTION: Pair = (2_050, 3_300)

# Temporary deduction from age 65, reduced by 6% of income above the start (for each spouse).
SENIOR_BONUS_DEDUCTION: Pair = (6_000, 12_000)
SENIOR_BONUS_LAST_YEAR = 2028
SENIOR_BONUS_PHASE_OUT_START: Pair = (75_000, 150_000)
SENIOR_BONUS_PHASE_OUT_RATE: Pair = (.06, .12)

# Up to 50% of benefits are taxable above the first amount and up to 85% above the second.
# The law does not adjust these amounts for inflation, so their real value falls every year.
BENEFIT_TAX_THRESHOLDS: tuple[Pair, Pair] = ((25_000, 34_000), (32_000, 44_000))


# --- States ----------------------------------------------------------------------
STATES: dict[str, StateTax] = {
    "AL": StateTax(
        "Alabama", _doubled((0, .02), (500, .04), (3_000, .05)),
        deduction=ByIncome(((25_500, 4_500), (35_500, 4_000)), ((25_500, 11_500), (35_500, 8_000)), state_income=True),
        exclusion=((65, 6_000, 12_000),), federal_tax_deduction=(NO_LIMIT, NO_LIMIT)),
    "AK": StateTax("Alaska"),
    "AZ": StateTax(
        "Arizona", _flat(.025), deduction=(16_100, 32_200), age_65_deduction=(2_100, 4_200), senior_bonus=True, gains_taxed=.75),
    "AR": StateTax(
        "Arkansas", _doubled((0, 0), (5_600, .02), (11_200, .03), (16_000, .034), (26_400, .037)), deduction=(2_470, 4_940),
        credit=(29, 58), age_65_credit=(29, 58), exclusion=((0, 6_000, 12_000),), exclusion_covers_iras_from=59.5, gains_taxed=.5),
    "CA": StateTax(
        "California",
        _doubled((0, .01), (11_456, .02), (27_157, .04), (42_861, .06), (59_498, .08), (75_197, .093), (384_109, .103), (460_927, .113), (768_213, .123)),
        deduction=(5_900, 11_800), credit=(158, 316), age_65_credit=(158, 316)),
    "CO": StateTax(
        "Colorado", _flat(.044), deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300), senior_bonus=True,
        exclusion=((55, 20_000, 40_000), (65, 24_000, 48_000)), exclusion_less_benefits="taxable"),
    "CT": StateTax(
        "Connecticut", _doubled((0, .02), (10_000, .045), (50_000, .055), (100_000, .06), (200_000, .065), (250_000, .069), (500_000, .0699)),
        deduction=ByIncome(((30_000, 15_000), (45_000, 0)), ((48_000, 24_000), (72_000, 0)), state_income=True),
        exclusion=((0, NO_LIMIT, NO_LIMIT),), exclusion_share=ByIncome(((72_500, 1), (89_167, 0)), ((95_000, 1), (128_333, 0))),
        benefits_taxed=ByIncome(((75_000, 0), (75_001, .294)), ((100_000, 0), (100_001, .294)))),
    "DE": StateTax(
        "Delaware", _doubled((0, 0), (2_000, .022), (5_000, .039), (10_000, .048), (20_000, .052), (25_000, .0555), (60_000, .066)),
        deduction=(3_250, 6_500), age_65_deduction=(2_500, 5_000), credit=(110, 220), age_65_credit=(110, 220),
        exclusion=((60, 12_500, 25_000),), exclusion_covers_gains_from=0),
    "DC": StateTax(
        "District of Columbia", _doubled((0, .04), (10_000, .06), (40_000, .065), (60_000, .085), (250_000, .0925), (500_000, .0975), (1_000_000, .1075)),
        deduction=(15_000, 30_000), age_65_deduction=(2_050, 3_300), senior_bonus=True),
    "FL": StateTax("Florida"),
    "GA": StateTax(
        "Georgia", _flat(.0499), deduction=(15_000, 30_000), exclusion=((62, 35_000, 70_000), (65, 65_000, 130_000)), exclusion_covers_gains_from=0),
    "HI": StateTax(
        "Hawaii", _doubled((0, .014), (9_600, .032), (14_400, .055), (19_200, .064), (24_000, .068), (36_000, .072), (48_000, .076),
                           (125_000, .079), (175_000, .0825), (225_000, .09), (275_000, .10), (325_000, .11)),
        deduction=(9_144, 18_288), age_65_deduction=(1_144, 2_288)),
    "ID": StateTax(
        "Idaho", _doubled((0, 0), (4_923, .053)), deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300), senior_bonus=True,
        credit=(145, 300)),
    "IL": StateTax("Illinois", _flat(.0495), deduction=(2_925, 5_850), age_65_deduction=(1_000, 2_000), exclusion=((0, NO_LIMIT, NO_LIMIT),)),
    "IN": StateTax(
        "Indiana", _flat(.0295), deduction=(1_000, 2_000), age_65_deduction=(1_000, 2_000),
        note="Indiana counties add income tax of 0.5% to 3%, which is not included."),
    "IA": StateTax("Iowa", _flat(.038), deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300), exclusion=((55, NO_LIMIT, NO_LIMIT),)),
    "KS": StateTax("Kansas", _doubled((0, .052), (23_000, .0558)), deduction=(12_765, 26_560), age_65_deduction=(850, 1_400)),
    "KY": StateTax("Kentucky", _flat(.035), deduction=(3_360, 6_720), age_65_credit=(40, 80), exclusion=((0, 31_110, 62_220),)),
    "LA": StateTax("Louisiana", _flat(.03), deduction=(12_838, 25_676), exclusion=((65, 12_324, 24_648),)),
    "ME": StateTax(
        "Maine", (((0, .058), (27_400, .0675), (64_850, .0715), (1_000_000, .0915)), ((0, .058), (54_850, .0675), (129_750, .0715), (1_500_000, .0915))),
        deduction=ByIncome(((102_250, 21_000), (177_250, 5_300)), ((204_550, 42_000), (354_550, 10_600)), state_income=True),
        age_65_deduction=(2_050, 3_300), exclusion=((59.5, 49_824, 99_648),), exclusion_less_benefits="received",
        exclusion_share=ByIncome(((127_900, 1), (227_900, 0)), ((255_800, 1), (355_800, 0)))),
    "MD": StateTax(
        "Maryland", (
            ((0, .02), (1_000, .03), (2_000, .04), (3_000, .0475), (100_000, .05), (125_000, .0525), (150_000, .055), (250_000, .0575), (500_000, .0625), (1_000_000, .065)),
            ((0, .02), (1_000, .03), (2_000, .04), (3_000, .0475), (150_000, .05), (175_000, .0525), (225_000, .055), (300_000, .0575), (600_000, .0625), (1_200_000, .065))),
        deduction=(6_600, 13_250), age_65_deduction=(1_000, 2_000),
        age_65_credit=(1_000, 1_750), credit_share=ByIncome(((100_000, 1), (100_001, 0)), ((150_000, 1), (150_001, 0))),
        exclusion=((65, 40_600, 81_200),), exclusion_covers_iras_from=NO_LIMIT, exclusion_less_benefits="received",
        note="Maryland counties add income tax of 2.25% to 3.3%, which is not included."),
    "MA": StateTax("Massachusetts", _flat(.05), deduction=(4_400, 8_800), age_65_deduction=(700, 1_400)),
    "MI": StateTax("Michigan", _flat(.0425), deduction=(5_900, 11_800), exclusion=((59.5, 67_610, 135_220),)),
    "MN": StateTax(
        "Minnesota", (((0, .0535), (33_310, .068), (109_430, .0785), (203_150, .0985)), ((0, .0535), (48_700, .068), (193_480, .0785), (337_930, .0985))),
        deduction=(15_300, 30_600), age_65_deduction=(2_000, 3_200),
        benefits_taxed=ByIncome(((86_410, 0), (126_410, 1)), ((110_780, 0), (150_780, 1)))),
    "MS": StateTax("Mississippi", _doubled((0, 0), (10_000, .04)), deduction=(8_300, 16_600), age_65_deduction=(1_500, 3_000), exclusion=((0, NO_LIMIT, NO_LIMIT),)),
    "MO": StateTax(
        "Missouri", _doubled((0, 0), (1_348, .02), (2_696, .025), (4_044, .03), (5_392, .035), (6_740, .04), (8_088, .045), (9_436, .047)),
        deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300), gains_taxed=0),
    "MT": StateTax(
        "Montana", _doubled((0, .047), (47_500, .0565)), deduction=(16_100, 32_200), age_65_deduction=(7_860, 14_920), senior_bonus=True,
        benefits_taxed=(1, 1), gains_taxed=.7),
    "NE": StateTax(
        "Nebraska", (((0, .0246), (4_130, .0351), (24_760, .0455)), ((0, .0246), (8_250, .0351), (49_530, .0455))),
        deduction=(8_850, 17_700), age_65_deduction=(2_050, 3_400), credit=(176, 352), capped_at_federal_tax=True),
    "NV": StateTax("Nevada"),
    "NH": StateTax("New Hampshire"),
    # Above $100,000 of income New Jersey excludes a share of the whole pension. Below it, single filers exclude up to $75,000, given here as a falling share.
    "NJ": StateTax(
        "New Jersey", (
            ((0, .014), (20_000, .0175), (35_000, .035), (40_000, .05525), (75_000, .0637), (500_000, .0897), (1_000_000, .1075)),
            ((0, .014), (20_000, .0175), (50_000, .0245), (70_000, .035), (80_000, .05525), (150_000, .0637), (500_000, .0897), (1_000_000, .1075))),
        deduction=(1_000, 2_000), age_65_deduction=(1_000, 2_000), exclusion=((62, NO_LIMIT, NO_LIMIT),), exclusion_covers_gains_from=0,
        exclusion_share=ByIncome(
            ((75_000, 1), (100_000, .75), (100_001, .375), (125_000, .375), (125_001, .1875), (150_000, .1875), (150_001, 0)),
            ((100_000, 1), (100_001, .5), (125_000, .5), (125_001, .25), (150_000, .25), (150_001, 0)), state_income=True)),
    "NM": StateTax(
        "New Mexico", (
            ((0, .015), (5_500, .032), (16_500, .043), (33_500, .047), (66_500, .049), (210_000, .059)),
            ((0, .015), (8_000, .032), (25_000, .043), (50_000, .047), (100_000, .049), (315_000, .059))),
        deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300),
        benefits_taxed=ByIncome(((100_000, 0), (100_001, 1)), ((150_000, 0), (150_001, 1)))),
    "NY": StateTax(
        "New York", (
            ((0, .039), (8_500, .044), (11_700, .0515), (13_900, .054), (80_650, .059), (215_400, .0685), (1_077_550, .0965)),
            ((0, .039), (17_150, .044), (23_600, .0515), (27_900, .054), (161_550, .059), (323_200, .0685), (2_155_350, .0965))),
        deduction=(8_000, 16_050), exclusion=((59.5, 20_000, 40_000),),
        note="New York City residents pay a further city income tax of about 3% to 3.9%, which is not included."),
    "NC": StateTax("North Carolina", _flat(.0399), deduction=(12_750, 25_500)),
    "ND": StateTax(
        "North Dakota", (((0, 0), (49_575, .0195), (250_400, .025)), ((0, 0), (82_800, .0195), (304_850, .025))),
        deduction=(16_100, 32_200), age_65_deduction=(2_050, 3_300), senior_bonus=True, gains_taxed=.6),
    "OH": StateTax("Ohio", _same((0, 0), (26_050, .0275)), deduction=(2_150, 4_300)),
    "OK": StateTax(
        "Oklahoma", _doubled((0, 0), (3_750, .025), (4_900, .035), (7_200, .045)), deduction=(7_350, 14_700), exclusion=((0, 10_000, 20_000),)),
    "OR": StateTax(
        "Oregon", _doubled((0, .0475), (4_550, .0675), (11_400, .0875), (125_000, .099)), deduction=(2_910, 5_820), age_65_deduction=(1_200, 2_000),
        credit=(263, 526), credit_share=ByIncome(((100_000, 1), (100_001, 0)), ((200_000, 1), (200_001, 0))),
        federal_tax_deduction=ByIncome(((125_000, 8_750), (145_000, 0)), ((250_000, 8_750), (290_000, 0)))),
    "PA": StateTax("Pennsylvania", _flat(.0307), exclusion=((59.5, NO_LIMIT, NO_LIMIT),)),
    "RI": StateTax(
        "Rhode Island", _same((0, .0375), (82_050, .0475), (186_450, .0599)), deduction=(16_450, 32_900), exclusion=((67, 50_000, 100_000),), exclusion_covers_iras_from=NO_LIMIT,
        exclusion_share=ByIncome(((110_500, 1), (110_501, 0)), ((138_100, 1), (138_101, 0))),
        benefits_taxed=ByIncome(((110_500, 0), (110_501, 1)), ((138_100, 0), (138_101, 1)))),
    "SC": StateTax(
        "South Carolina", _same((0, .0199), (30_000, .0521)),
        deduction=ByIncome(((40_000, 15_000), (95_000, 0)), ((80_000, 30_000), (190_000, 0))),
        exclusion=((0, 3_000, 6_000), (65, 15_000, 30_000)), exclusion_covers_gains_from=65, gains_taxed=.56),
    "SD": StateTax("South Dakota"),
    "TN": StateTax("Tennessee"),
    "TX": StateTax("Texas"),
    # Utah taxes all income at 4.45% less a credit that shrinks with income, which works out as these brackets.
    "UT": StateTax(
        "Utah", _doubled((0, 0), (21_027, .0575), (93_004, .0445)), age_65_deduction=(2_050, 3_300),
        benefits_taxed=ByIncome(((54_000, 0), (90_000, 1)), ((90_000, 0), (150_000, 1)))),
    "VT": StateTax(
        "Vermont", (((0, .0335), (50_750, .066), (122_850, .076), (256_300, .0875)), ((0, .0335), (84_700, .066), (204_750, .076), (312_050, .0875))),
        deduction=(13_250, 26_500), age_65_deduction=(1_300, 2_600),
        benefits_taxed=ByIncome(((55_000, 0), (65_000, 1)), ((70_000, 0), (80_000, 1)))),
    "VA": StateTax(
        "Virginia", _doubled((0, .02), (3_000, .03), (5_000, .05), (17_000, .0575)), deduction=(9_680, 19_360), age_65_deduction=(800, 1_600),
        exclusion=((65, 12_000, 24_000),), exclusion_covers_gains_from=0,
        exclusion_share=ByIncome(((50_000, 1), (62_000, 0)), ((75_000, 1), (99_000, 0)), state_income=True)),
    "WA": StateTax(
        "Washington", gains_brackets=((0, 0), (290_000, .07), (1_290_000, .099)),
        note="Washington taxes long-term gains above \\$290,000 a year. The income tax due to start there in 2028 on income above \\$1 million is not included."),
    "WV": StateTax(
        "West Virginia", _same((0, .0211), (10_000, .0281), (25_000, .0316), (40_000, .0422), (60_000, .0458)), deduction=(2_000, 4_000),
        exclusion=((65, 8_000, 16_000),), exclusion_covers_gains_from=0, exclusion_less_benefits="taxable"),
    "WI": StateTax(
        "Wisconsin", (((0, .035), (15_110, .044), (51_950, .053), (332_720, .0765)), ((0, .035), (20_150, .044), (69_260, .053), (443_630, .0765))),
        deduction=ByIncome(((20_120, 14_660), (136_453, 700)), ((29_040, 27_240), (159_690, 1_400)), state_income=True),
        age_65_deduction=(250, 500), exclusion=((67, 24_000, 48_000),), gains_taxed=.7),
    "WY": StateTax("Wyoming"),
}
