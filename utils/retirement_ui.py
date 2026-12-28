"""Retirement calculator inputs and results. Outcomes update as inputs change."""

from datetime import date

import numpy as np
import streamlit as st

from utils.income_tax import TaxProfile
from utils.portfolio_exports import csv_bytes
from utils.retirement import (
    SCENARIOS, SEED, RetirementPlan, balances_by_age, earliest_age, in_future_dollars, income_schedule, market_scenarios, retirement_chances,
)
from utils.retirement_charts import balance_chart, chance_chart
from utils.social_security import EARLIEST_CLAIM_AGE, LATEST_CLAIM_AGE, claiming_factor
from utils.tax_tables import STATES, TAX_YEAR


FILING_STATUSES = ["Single", "Married filing jointly"]
LATE_RETIREMENT_AGE = 75


def _input(widget, label: str, name: str, default, **options):
    """Create a widget whose value survives page switches, which clear widget state.

    If other inputs change its limits, a stored value moves to the nearest limit, or
    clears when the input is optional.
    """
    saved = st.session_state.setdefault("retirement_inputs", {})
    key = f"retirement_{name}"
    value = st.session_state.get(key, saved.get(name, default))
    if value is not None and "min_value" in options:
        nearest = min(max(value, options["min_value"]), options["max_value"])
        value = None if default is None and nearest != value else nearest
    st.session_state[key] = value
    saved[name] = widget(label, key=key, **options)
    return saved[name]


def _dollars(amount: float) -> str:
    # Streamlit reads a pair of plain dollar signs as a formula.
    return rf"\${amount:,.0f}"


def _percent(chance: float) -> str:
    # Rounded down, so a chance just short of the confidence level never appears to reach it.
    return f"{np.floor(chance * 100 + 1e-9):.0f}%"


def _social_security_inputs(current_age: int, year: int) -> tuple[float, int]:
    """Return yearly benefits as claimed and the age they start."""
    if not _input(st.toggle, "Include Social Security", "social_security", True):
        return 0.0, current_age
    receiving = current_age >= LATEST_CLAIM_AGE or (
        current_age >= EARLIEST_CLAIM_AGE and _input(st.checkbox, "I already receive Social Security", "receiving", False))
    columns = st.columns(3)
    if receiving:
        monthly = _input(columns[0].number_input, "Monthly benefit you receive ($)", "benefit_received", 2_500, min_value=0, max_value=20_000, step=100,
                         help="Before any tax or Medicare premium is taken out. Couples: add both benefits together.")
        claim_age, factor = current_age, 1.0
    else:
        monthly = _input(columns[0].number_input, "Monthly benefit at full retirement age ($)", "benefit", 2_500, min_value=0, max_value=20_000, step=100,
                         help="Shown on your statement at ssa.gov/myaccount, in today's dollars. Full retirement age is 67 for anyone born in 1960 or later. Couples: add both benefits together.")
        claim_age = _input(columns[1].number_input, "Age you start benefits", "claim_age", 67, min_value=max(EARLIEST_CLAIM_AGE, current_age), max_value=LATEST_CLAIM_AGE,
                           help="Starting before full retirement age lowers the benefit for life. Waiting raises it until age 70.")
        factor = claiming_factor(claim_age, year - current_age)
    counted = _input(columns[2].number_input, "Share of benefit to count (%)", "benefit_share", 100, min_value=0, max_value=100, step=1,
                     help="100% assumes benefits are paid in full. The 2026 Trustees report projects that the program could pay about 78% once its trust fund runs out in late 2032, unless the law changes.")
    benefit = 12 * monthly * factor * counted / 100
    if benefit:
        st.caption(f"Counted as {_dollars(benefit)} a year in today's dollars, from age {claim_age}.")
    return benefit, claim_age


def _tax_inputs() -> TaxProfile | None:
    if not _input(st.toggle, "Estimate income taxes", "taxes", True, help="When off, the income you need must already cover your taxes."):
        return None
    left, right = st.columns(2)
    state = _input(left.selectbox, "State of residence in retirement", "state", None, options=sorted(STATES, key=lambda code: STATES[code].name),
                   format_func=lambda code: STATES[code].name, index=None, placeholder="Choose a state")
    filing = _input(right.selectbox, "Filing status", "filing", FILING_STATUSES[0], options=FILING_STATUSES,
                    help="Joint estimates assume both spouses are the same age.")
    if state is None:
        st.info("Choose a state to add state income tax. Only federal tax is estimated so far.")
    elif STATES[state].note:
        st.caption(STATES[state].note)
    columns = st.columns(3)
    pretax = _input(columns[0].number_input, "Savings in pre-tax accounts (%)", "pretax", 100, min_value=0, max_value=100, step=5,
                    help="Traditional 401(k), 403(b), and IRA money, which is taxed as income when withdrawn. Withdrawals are taken from every account type in these proportions.")
    roth = _input(columns[1].number_input, "Savings in Roth accounts (%)", "roth", 0, min_value=0, max_value=100, step=5,
                  help="Treated as tax-free. Anything not in pre-tax or Roth accounts is treated as a taxable investment account.")
    if pretax + roth > 100:
        raise ValueError("Pre-tax and Roth accounts add up to more than 100% of your savings. Lower one of them.")
    gain = 0
    if pretax + roth < 100:
        gain = _input(columns[2].number_input, "Gains in the taxable account (%)", "gain", 50, min_value=0, max_value=100, step=5,
                      help=f"The part of the remaining {100 - pretax - roth}% of savings that is long-term gain rather than money you put in. Only gains are taxed.")
    return TaxProfile(state, filing == FILING_STATUSES[1], pretax / 100, (100 - pretax - roth) / 100 * gain / 100)


def _plan_inputs() -> tuple[RetirementPlan, float, int | None]:
    """Return the plan, the confidence wanted, and the optional age to check."""
    year = date.today().year
    with st.container(border=True):
        columns = st.columns(3)
        current_age = _input(columns[0].number_input, "Current age", "current_age", 40, min_value=18, max_value=100)
        end_age = _input(columns[1].number_input, "Plan until age", "end_age", 95, min_value=current_age + 1, max_value=110,
                             help="The birthday your money must last until. About one in seven people aged 65 today will live to at least 95, so planning to an average lifespan is risky.")
        target_age = _input(columns[2].number_input, "Retirement age to check (optional)", "target_age", None, min_value=current_age, max_value=end_age - 1, value=None,
                            help="Shows the chance of success and yearly plan for this age instead of the earliest one.")
        savings = _input(columns[0].number_input, "Retirement savings today ($)", "savings", 300_000, min_value=0, max_value=1_000_000_000, step=10_000)
        saving = _input(columns[1].number_input, "Monthly saving until you retire ($)", "monthly_saving", 2_500, min_value=0, max_value=10_000_000, step=100,
                        help="Everything you add to savings while working, including employer contributions. Assumed to rise with inflation.")
        income = _input(columns[2].number_input, "Annual income needed in retirement ($)", "income_needed", 80_000, min_value=0, max_value=100_000_000, step=1_000,
                        help="What you would want to spend each year at today's prices. Income tax is added on top when the tax estimate is on. Include health costs: insurance until Medicare starts at 65, and Medicare premiums after that.")
        legacy = _input(columns[0].number_input, "Amount to leave behind ($)", "legacy", 0, min_value=0, max_value=1_000_000_000, step=10_000,
                        help="Savings that must remain at the end of the plan, in today's dollars.")
        confidence = _input(columns[1].number_input, "Confidence level (%)", "confidence", 90, min_value=50, max_value=99,
                            help="The share of simulated market scenarios in which your money must last. Higher is safer and gives a later age.")
        inflation = _input(columns[2].number_input, "Inflation (% a year)", "inflation", 3.0, min_value=0.0, max_value=15.0, step=.25,
                           help="How fast prices rise. The income you need, Social Security, your monthly saving, and the amount you leave behind all grow at this rate from today.")
    with st.container(border=True):
        benefit, benefit_age = _social_security_inputs(current_age, year)
    with st.container(border=True):
        taxes = _tax_inputs()
    with st.expander("Market assumptions"):
        left, right = st.columns(2)
        annual_return = _input(left.number_input, "Return after fees, including inflation (% a year)", "annual_return", 6.0, min_value=-5.0, max_value=20.0, step=.25,
                               help="Compound yearly growth, with nothing taken off for inflation. One point more or less typically moves the answer by two to five years.")
        volatility = _input(right.number_input, "Volatility (% a year)", "volatility", 11.0, min_value=0.0, max_value=50.0, step=.5,
                            help="How much returns vary from year to year. The default, 11%, is close to the historical average for a mix of 60% US stocks and 40% bonds: "
                                 "about 11% to 12% since 1926, and 9% to 10% since the 1970s. Use a higher figure if you hold more stocks.")
        plan = RetirementPlan(current_age, end_age, savings, saving, income, legacy, benefit, benefit_age, taxes,
                              annual_return / 100, inflation / 100, volatility / 100, year)
        st.caption(f"With {inflation:g}% inflation, the real return is about {plan.real_return:.1%} a year. "
                   "The defaults suit a mix of about 60% stocks and 40% bonds. The same mix is assumed before and after retirement.")
    return plan, confidence / 100, target_age


def _cautions(plan: RetirementPlan, age: int) -> list[str]:
    """Return costs the estimate leaves out that matter when stopping work at this age."""
    cautions = []
    accounts = st.session_state["retirement_inputs"]
    if age < 60 and plan.taxes is not None and accounts["pretax"] + accounts["roth"]:
        cautions.append("Before age 59½, pre-tax withdrawals and Roth earnings usually carry an extra 10% federal tax, which is not included. "
                        "There are exceptions, such as a 401(k) from an employer you leave at 55 or later.")
    if age < 60 and plan.annual_benefit and plan.benefit_age > plan.current_age:
        cautions.append(f"Social Security statements assume you keep working until you claim. Stopping at {age} would usually lower your benefit, so consider entering a smaller one.")
    return cautions


def _plan_metadata(plan: RetirementPlan) -> dict:
    details = {
        "Current age": plan.current_age, "Plan until age": plan.end_age, "Savings today ($)": plan.savings, "Monthly saving ($)": plan.monthly_saving,
        "Annual income needed ($)": plan.income_needed, "Amount to leave behind ($)": plan.legacy,
        "Social Security ($ a year)": round(plan.annual_benefit, 2), "Social Security from age": plan.benefit_age if plan.annual_benefit else None,
        "Return including inflation (%)": round(plan.annual_return * 100, 2), "Inflation (%)": round(plan.inflation * 100, 2),
        "Volatility (%)": round(plan.volatility * 100, 2), "Scenarios": SCENARIOS, "Seed": SEED,
        "Amounts entered": "Today's dollars", "Amounts by age": "Future dollars",
    }
    if plan.taxes is None:
        return details | {"Income tax": "Not estimated"}
    return details | {
        "Income tax": f"{TAX_YEAR} rules", "State": "Not chosen" if plan.taxes.state is None else STATES[plan.taxes.state].name,
        "Filing status": FILING_STATUSES[plan.taxes.joint], "Withdrawals taxed as income (%)": round(plan.taxes.pretax_share * 100, 2),
        "Withdrawals taxed as gains (%)": round(plan.taxes.gain_share * 100, 2),
    }


def _tax_estimates(taxes: TaxProfile | None) -> dict[str, tuple[str, str]]:
    """Return the tax columns to show, each with whose tax it is and what the estimate is based on."""
    if taxes is None:
        return {}
    basis = f"Based on the {{}} income tax rules published for {TAX_YEAR}, with brackets assumed to rise with inflation after that."
    estimates = {"Federal income tax": ("Federal", basis.format("federal"))}
    if taxes.state is not None:
        state = STATES[taxes.state]
        estimates["State income tax"] = (state.name, basis.format(state.name) if state.brackets else f"{state.name} does not tax retirement income as of {TAX_YEAR}.")
    return estimates


def _render_results(plan: RetirementPlan, confidence: float, target_age: int | None) -> None:
    growth = market_scenarios(plan)
    today = income_schedule(plan)
    schedule = in_future_dollars(today, plan)
    chances = retirement_chances(plan, growth)
    earliest = earliest_age(chances, confidence)
    shown = target_age if target_age is not None else earliest
    taxes = _tax_estimates(plan.taxes)

    def age_label(age: int | None) -> str:
        return "Not reached" if age is None else "Now" if age == plan.current_age else str(age)

    st.subheader("When you could retire")
    with st.container(horizontal=True):
        st.metric(f"Earliest age, {confidence:.0%} confidence", age_label(earliest), border=True,
                  help=f"The first age at which your money lasts in at least {confidence:.0%} of {SCENARIOS:,} simulated market scenarios.")
        st.metric("Earliest age, even odds", age_label(earliest_age(chances, .5)), border=True,
                  help="The first age at which your money lasts in at least half of the scenarios. This is close to the answer from assuming average returns every year.")
        if target_age is not None:
            st.metric(f"Chance at {target_age}", _percent(chances[target_age]), border=True,
                      help="The share of scenarios in which your money lasts if you retire at this age.")
        if shown is not None:
            for column, (name, basis) in taxes.items():
                amount = today.loc[shown, column]
                first_year = f" This is for the first year of retirement, in that year's dollars. In today's dollars it is {_dollars(amount)}." if amount else ""
                st.metric(f"{name} tax at {shown}", f"${schedule.loc[shown, column]:,.0f}", border=True, help=basis + first_year)

    advice = "Saving more, needing less income, or accepting a lower confidence level would help."
    if earliest is None:
        st.warning(f"No retirement age reaches {confidence:.0%} confidence with these inputs. The best is {_percent(chances.max())}, at age {chances.idxmax()}. {advice}")
    else:
        sources = "savings and Social Security" if plan.annual_benefit else "savings"
        after_tax = "" if plan.taxes is None else " after income tax"
        legacy = f" and left at least {_dollars(plan.legacy)}" if plan.legacy else ""
        st.markdown(f"Retiring at **{earliest}** worked in {_percent(chances[earliest])} of scenarios. In today's dollars, "
                    f"{sources} paid {_dollars(plan.income_needed)} a year{after_tax} until age {plan.end_age}{legacy}.")
        if earliest > max(LATE_RETIREMENT_AGE, plan.current_age):
            st.warning(f"{earliest} is later than most people can keep working. {advice}")
    if shown is not None:
        for caution in _cautions(plan, shown):
            st.warning(caution)

    marked = {} if earliest is None else {"Earliest": earliest}
    if target_age is not None and target_age != earliest:
        marked["Checked"] = target_age
    last_age = max(LATE_RETIREMENT_AGE, plan.current_age + 10, *(age + 5 for age in marked.values()))
    st.plotly_chart(chance_chart(chances.loc[:last_age], confidence, marked), key="retirement_chances")
    st.caption("These are simulated scenarios under your assumptions, not forecasts. For education only, not financial or tax advice.")
    if shown is None:
        return

    st.subheader(f"Yearly plan if you retire at {shown}")
    balances = in_future_dollars(balances_by_age(plan, growth, shown, confidence), plan)
    st.plotly_chart(balance_chart(balances, shown), key="retirement_balances")
    columns = ["Income needed", "Social Security", "Withdrawal", *taxes]
    export = balances.join(schedule.loc[shown:, columns])
    export.insert(0, "Year", plan.start_year + np.arange(len(export)))
    low = balances.columns[-1]
    table = export.loc[shown:, ["Year", *columns, "Median", low]].rename(columns={"Median": "Median savings"})
    # Headings show help when pointed at but have no icon, so two carry their own question marks. Short labels keep every column in view on a laptop.
    headings = {
        "Federal income tax": "Federal tax",
        "State income tax": "State tax",
        "Median savings": st.column_config.Column("Median savings (?)", help=(
            f"Your savings at the start of that age if you retire at {shown}, after growth and withdrawals. This is the middle result: half of the {SCENARIOS:,} scenarios had more and half had less. "
            f"The amount to leave behind is the least that {confidence:.0%} of scenarios must keep, so the middle result usually ends higher.")),
        low: st.column_config.Column(f"At {confidence:.0%} confidence (?)", help=(
            f"The least you would have at the start of that age in {confidence:.0%} of scenarios if you retire at {shown}, after growth and withdrawals. "
            f"When the chance of success is {confidence:.0%} or more, this ends at or above the amount to leave behind.")),
    }
    st.dataframe(table.style.format("${:,.0f}", subset=[*columns, "Median savings", low]), column_config=headings, placeholder="")
    legacy = f", when the {_dollars(plan.legacy)} to leave behind will be {_dollars(plan.legacy * (1 + plan.inflation) ** (plan.end_age - plan.current_age))}" if plan.legacy else ""
    st.caption(f"Amounts are in each year's dollars. Income needed and Social Security rise {plan.inflation * 100:g}% a year from today. "
               f"If you retire at {shown}, half of scenarios have more than the median savings, and {confidence:.0%} have at least the amount in the last column. "
               f"The last row is the end of the plan{legacy}.")
    metadata = _plan_metadata(plan)
    st.download_button("Download yearly plan", csv_bytes(export.round(2), {"Retirement age": shown} | metadata), file_name="retirement_yearly_plan.csv", mime="text/csv")
    st.download_button("Download chance by retirement age", csv_bytes((chances * 100).round(2).rename("Chance of success (%)").to_frame(), metadata),
                       file_name="retirement_chances.csv", mime="text/csv")


def _render_method() -> None:
    with st.expander("How this is calculated"):
        st.markdown(
            f"- **Scenarios:** {SCENARIOS:,} simulated futures. Each month's return is drawn independently around your return and "
            "volatility. Real markets have sharper crashes and longer slumps. The same inputs always give the same answer.\n"
            "- **Earliest age:** for each age, a scenario works if the savings built up by then can pay every later withdrawal and still "
            "leave the amount you chose. The chance of success is the share of scenarios that work.\n"
            "- **Inflation:** you enter amounts in today's dollars. The income you need, Social Security, your monthly saving, and the amount you leave behind "
            "then rise at your inflation rate. The tax figures, savings chart, and yearly table show the resulting future dollars.\n"
            f"- **Federal tax:** {TAX_YEAR} brackets, standard deduction, extra deductions from age 65, long-term gains rates, and the tax on Social Security.\n"
            f"- **State tax:** each state's {TAX_YEAR} brackets, deductions, retirement-income exclusions, and Social Security rules, in simplified form. "
            f"Most figures come from [PolicyEngine](https://policyengine.org/us). A few amounts that states had not published for {TAX_YEAR} are estimated from {TAX_YEAR - 1}.\n"
            "- **Later years:** brackets are assumed to rise with inflation. The income levels at which Social Security becomes taxable are fixed by law, "
            "so inflation makes more of it taxable over time. The federal deduction of up to \\$6,000 for people 65 and over ends after 2028.\n"
            "- **Social Security:** counted from the age you start benefits, or from retirement if that is later.\n"
            "- **Not included:** county and city income tax, itemized deductions, required minimum distributions, the 10% early-withdrawal tax, "
            "Medicare premium surcharges, the 3.8% net investment income tax, spouses of different ages, and changes after a spouse dies."
        )


def render_retirement_calculator() -> None:
    try:
        plan, confidence, target_age = _plan_inputs()
    except ValueError as exc:
        st.error(str(exc))
        return
    if plan.taxes is not None and plan.start_year > TAX_YEAR + 1:
        st.warning(f"The tax estimate still uses {TAX_YEAR} rules, which are now out of date.")
    _render_results(plan, confidence, target_age)
    _render_method()
