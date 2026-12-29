import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from utils.retirement_ui import GREEN, RED
from utils.tax_tables import TAX_YEAR


ROOT = Path(__file__).resolve().parents[1]
PAGE = "pages/6_🌅_Retirement_Calculator.py"


@pytest.fixture
def calendar():
    with patch("utils.retirement_ui.date") as calendar:
        calendar.today.return_value = date(TAX_YEAR, 7, 1)
        yield calendar


@pytest.fixture
def app(calendar):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.switch_page(PAGE).run()
    assert not app.exception
    return app


def number(app, name):
    return app.number_input(key=f"retirement_{name}")


def metrics(app):
    assert not app.exception
    return {metric.label: metric.value for metric in app.metric}


def captions(app):
    return " ".join(caption.value for caption in app.caption)


def sensitivity(app):
    """Return the sensitivity table by change, without the asterisks that make its headers bold."""
    table = app.table[0].value
    assert all(header.startswith("**") and header.endswith("**") for header in table)
    return table.rename(columns=lambda header: header.strip("*")).set_index("One change at a time")


def colored(app, color):
    """Return the changes whose whole row has this color in the sensitivity table."""
    cells = "".join(rule for rule in app.table[0].proto.arrow_data.styler.styles.splitlines() if color in rule)
    table = sensitivity(app)
    return [change for row, change in enumerate(table.index) if all(f"_row{row}_col{column}" in cells for column in range(len(table.columns) + 1))]


def test_defaults_give_an_age_and_federal_tax_without_market_data(app):
    shown = metrics(app)
    assert 65 <= int(shown["Earliest age, 90% confidence"]) <= 75
    assert int(shown["Earliest age, even odds"]) < int(shown["Earliest age, 90% confidence"])
    assert [label for label in shown if "tax" in label] == [f"Federal tax at {shown['Earliest age, 90% confidence']}"]
    assert "Choose a state" in app.info[0].value
    plan = app.dataframe[0].value
    assert "State income tax" not in plan
    assert plan.index[-1] == 95 and plan["Year"].iloc[-1] == TAX_YEAR + 55
    assert plan.loc[94].notna().all() and list(plan.columns[plan.loc[95].notna()]) == ["Year", "Median savings", "Savings, 90% confidence"]


def test_state_of_residence_adds_state_tax(app):
    app.selectbox(key="retirement_state").set_value("CA").run()
    shown = metrics(app)
    age = shown["Earliest age, 90% confidence"]
    assert shown[f"California tax at {age}"] != "$0" and not app.info
    assert (app.dataframe[0].value["State income tax"] > 0).any()
    app.selectbox(key="retirement_state").set_value("TX").run()
    assert "$0" in [value for label, value in metrics(app).items() if label.startswith("Texas tax")]
    app.selectbox(key="retirement_state").set_value("MD").run()
    assert any("Maryland counties" in caption.value for caption in app.caption)


def test_inflation_raises_the_yearly_plan_and_delays_retirement(app):
    assert any("With 3% inflation, the real return is about 2.9% a year" in caption.value for caption in app.caption)
    before = int(metrics(app)["Earliest age, 90% confidence"])
    number(app, "target_age").set_value(67).run()
    first = app.dataframe[0].value.loc[67]
    assert first["Income needed"] == pytest.approx(80_000 * 1.03 ** 27) and first["Social Security"] == pytest.approx(30_000 * 1.03 ** 27)
    assert metrics(app)["Federal tax at 67"] == f"${first['Federal income tax']:,.0f}"
    number(app, "inflation").set_value(4.0).run()
    assert int(metrics(app)["Earliest age, 90% confidence"]) > before
    number(app, "inflation").set_value(0.0).run()
    plan = app.dataframe[0].value.loc[:94]
    assert (plan["Income needed"] == 80_000).all() and (plan["Social Security"] == 30_000).all()


def test_yearly_plan_shows_whether_the_amount_to_leave_behind_is_kept(app):
    number(app, "legacy").set_value(500_000).run()
    needed = 500_000 * 1.03 ** 55
    assert any(rf"The last row is the end of the plan, when the \$500,000 to leave behind will be \${needed:,.0f}." in caption.value for caption in app.caption)
    earliest = int(metrics(app)["Earliest age, 90% confidence"])
    assert app.dataframe[0].value.loc[95, "Savings, 90% confidence"] >= needed
    number(app, "target_age").set_value(earliest - 1).run()
    assert app.dataframe[0].value.loc[95, "Savings, 90% confidence"] < needed
    number(app, "confidence").set_value(75).run()
    assert app.dataframe[0].value.loc[95, "Savings, 75% confidence"] >= needed


def test_help_explains_the_tax_year_savings_columns_and_volatility(app):
    app.selectbox(key="retirement_state").set_value("GA").run()
    federal, state = (metric.help for metric in app.metric if " tax at " in metric.label)
    assert f"federal income tax rules published for {TAX_YEAR}" in federal and f"Georgia income tax rules published for {TAX_YEAR}" in state
    headings = json.loads(app.dataframe[0].proto.columns)
    median, low = headings["Median savings"], headings["Savings, 90% confidence"]
    assert "(?)" in median["label"] and "half of the 5,000 scenarios had more and half had less" in median["help"]
    assert "the least that 90% of scenarios must keep" in median["help"]
    assert low["label"] == "At 90% confidence (?)" and "ends at or above the amount to leave behind" in low["help"]
    assert "standard deviation of monthly log returns" in number(app, "volatility").help and "11.3% from 1926 to 2018" in number(app, "volatility").help
    assert "geometric" in number(app, "annual_return").help
    assert "At 11% volatility, a 6% compound return equals an arithmetic average of about 6.6% a year." in captions(app)


def test_turning_taxes_off_removes_them_and_never_delays_retirement(app):
    before = int(metrics(app)["Earliest age, 90% confidence"])
    app.toggle(key="retirement_taxes").set_value(False).run()
    shown = metrics(app)
    assert int(shown["Earliest age, 90% confidence"]) <= before
    assert not any("tax" in label for label in shown) and "Federal income tax" not in app.dataframe[0].value


def test_checking_an_age_shows_its_chance_plan_and_cautions(app):
    number(app, "target_age").set_value(55).run()
    shown = metrics(app)
    assert 0 < int(shown["Chance at 55"].rstrip("%")) < 50
    assert app.dataframe[0].value.index[0] == 55
    assert len(app.warning) == 2 and "59½" in app.warning[0].value and "Social Security" in app.warning[1].value
    number(app, "pretax").set_value(0)
    number(app, "roth").set_value(100).run()
    assert len(app.warning) == 2
    number(app, "roth").set_value(0).run()
    assert len(app.warning) == 1 and "Social Security" in app.warning[0].value
    number(app, "current_age").set_value(60).run()
    assert number(app, "target_age").value is None and not any(label.startswith("Chance at") for label in metrics(app))


def test_an_age_just_short_of_the_confidence_level_does_not_appear_to_reach_it(app):
    just_short = int(metrics(app)["Earliest age, 90% confidence"]) - 1
    number(app, "target_age").set_value(just_short).run()
    assert int(metrics(app)[f"Chance at {just_short}"].rstrip("%")) < 90


def test_social_security_options(app):
    with_benefits = int(metrics(app)["Earliest age, 90% confidence"])
    number(app, "claim_age").set_value(70).run()
    assert r"Counted in today's dollars: \$37,200 a year from age 70." in captions(app)
    number(app, "benefit_share").set_value(78).run()
    assert r"\$29,016 a year from age 70." in captions(app)
    app.toggle(key="retirement_social_security").set_value(False).run()
    assert int(metrics(app)["Earliest age, 90% confidence"]) > with_benefits
    app.toggle(key="retirement_social_security").set_value(True).run()
    number(app, "current_age").set_value(66).run()
    app.checkbox(key="retirement_receiving").set_value(True).run()
    assert number(app, "benefit_received").value == 2_500
    assert r"\$23,400 a year from age 66." in captions(app)


def test_couples_get_separate_benefits_and_any_spousal_benefit(app):
    number(app, "target_age").set_value(70).run()
    alone = metrics(app)
    app.radio(key="retirement_household").set_value("A married couple").run()
    assert number(app, "spouse_age").value == 40 and number(app, "spouse_benefit").value == 0
    assert metrics(app)["Federal tax at 70"] < alone["Federal tax at 70"]
    for name, value in {"benefit": 3_000, "claim_age": 70, "spouse_claim_age": 70}.items():
        number(app, name).set_value(value)
    # Waiting raises 3,000 a month by 24% but leaves the spousal benefit at 1,500, for 5,220 together.
    app.run()
    assert r"\$62,640 a year from your age 70. This includes a spousal benefit of \$18,000 a year." in captions(app)
    assert app.dataframe[0].value.loc[70, "Social Security"] == pytest.approx(62_640 * 1.03 ** 30)
    number(app, "spouse_benefit").set_value(1_000)
    number(app, "spouse_age").set_value(43).run()
    assert r"\$14,880 a year from your age 67, then \$62,640 a year from your age 70. This includes a spousal benefit of \$3,120 a year." in captions(app)


def test_couples_can_already_receive_social_security(app):
    app.radio(key="retirement_household").set_value("A married couple").run()
    number(app, "current_age").set_value(68)
    number(app, "spouse_age").set_value(64).run()
    app.checkbox(key="retirement_receiving").set_value(True).run()
    # At 68 in 2026, full retirement age was 66 and 8 months. Starting at 67 added 4 months of credits, or 8/3%.
    spousal = 12 * 2_500 / (1 + 8 / 300) / 2
    assert rf"\$30,000 a year from your age 68, then \${30_000 + spousal:,.0f} a year from your age 71." in captions(app)
    app.checkbox(key="retirement_spouse_receiving").set_value(True).run()
    number(app, "spouse_benefit_received").set_value(900).run()
    assert r"\$40,800 a year from your age 68." in captions(app) and "spousal benefit" not in captions(app)


def test_ira_share_is_asked_only_where_it_changes_the_tax(app):
    number(app, "target_age").set_value(67).run()
    for state, asked, taxed_more in [("CA", False, False), ("MD", True, True), ("RI", True, True), ("AR", True, False)]:
        app.selectbox(key="retirement_state").set_value(state).run()
        assert ("retirement_ira" in [widget.key for widget in app.number_input]) == asked
        if asked:
            before = app.dataframe[0].value.loc[67, "State income tax"]
            number(app, "ira").set_value(100).run()
            assert (app.dataframe[0].value.loc[67, "State income tax"] > before) == taxed_more
            number(app, "ira").set_value(0).run()
    number(app, "pretax").set_value(0).run()
    assert "retirement_ira" not in [widget.key for widget in app.number_input]


def test_washington_gains_tax_applies_to_taxable_accounts(app):
    app.selectbox(key="retirement_state").set_value("WA")
    for name, value in {"savings": 60_000_000, "income_needed": 1_000_000, "target_age": 40}.items():
        number(app, name).set_value(value)
    app.run()
    assert metrics(app)["Washington tax at 40"] == "$0" and r"long-term gains above \$290,000 a year" in captions(app)
    number(app, "pretax").set_value(0).run()
    number(app, "gain").set_value(100).run()
    first = app.dataframe[0].value.loc[40]
    assert first["State income tax"] == pytest.approx(.07 * 1_000_000 + .099 * (first["Withdrawal"] - 1_290_000)) and first["Withdrawal"] > 1_290_000


def test_sensitivity_table_shows_how_the_answer_moves(app):
    table = sensitivity(app)
    age, chance = table.columns
    earliest = int(metrics(app)["Earliest age, 90% confidence"])
    assert (age, chance) == ("Earliest age, 90% confidence", f"Chance at {earliest}") and table.loc["As entered", age] == str(earliest)
    for case, result in table[age].drop("As entered").items():
        better = case in ("Return 1 percentage point higher", "Inflation 1 percentage point lower", "Spending 10% lower")
        years = earliest - int(result[:2]) if better else int(result[:2]) - earliest
        assert years > 0 and result.endswith(f"({years} year{'s' if years > 1 else ''} {'earlier' if better else 'later'})"), case
        assert (int(table.loc[case, chance].rstrip("%")) > int(table.loc["As entered", chance].rstrip("%"))) == better, case
    assert "each month's return independently" in captions(app)
    number(app, "target_age").set_value(60).run()
    assert sensitivity(app).columns[1] == "Chance at 60" and sensitivity(app).loc["As entered", age] == str(earliest)


def test_sensitivity_table_colors_the_largest_moves_in_chance(app):
    assert "What would change the answer (sensitivity analysis)?" in [heading.value for heading in app.subheader]
    for target in (None, 60):
        number(app, "target_age").set_value(target).run()
        chances = sensitivity(app).iloc[:, 1].str.rstrip("%").astype(int)
        assert chances.min() < chances["As entered"] < chances.max()
        assert colored(app, GREEN) == list(chances.index[chances == chances.max()])
        assert colored(app, RED) == list(chances.index[chances == chances.min()])
        assert f"Green marks the largest increase in the chance at {target or metrics(app)['Earliest age, 90% confidence']}, and red the largest decrease" in captions(app)
    # With this much saved every chance is 100%, so no change stands out.
    number(app, "savings").set_value(50_000_000).run()
    assert set(sensitivity(app).iloc[:, 1]) == {"100%"} and colored(app, GREEN) == colored(app, RED) == []


def test_enough_savings_means_now_and_too_little_is_explained(app):
    number(app, "savings").set_value(20_000_000).run()
    assert metrics(app)["Earliest age, 90% confidence"] == "Now"
    number(app, "savings").set_value(0)
    number(app, "income_needed").set_value(300_000).run()
    assert int(metrics(app)["Earliest age, 90% confidence"]) > 75 and "later than most people can keep working" in app.warning[0].value
    number(app, "monthly_saving").set_value(0).run()
    assert metrics(app)["Earliest age, 90% confidence"] == "Not reached"
    assert "No retirement age reaches 90% confidence" in app.warning[0].value and not app.dataframe
    assert sensitivity(app).loc["As entered"].tolist() == ["Not reached"]
    assert colored(app, GREEN) == colored(app, RED) == [] and "Green marks" not in captions(app)


def test_account_shares_above_100_percent_are_reported_and_recoverable(app):
    number(app, "roth").set_value(30).run()
    assert "more than 100%" in app.error[0].value and not app.metric
    number(app, "pretax").set_value(50).run()
    assert not app.error and number(app, "gain").value == 50 and metrics(app)


def test_out_of_date_tax_rules_are_flagged(app, calendar):
    calendar.today.return_value = date(TAX_YEAR + 1, 12, 31)
    assert not app.run().warning
    calendar.today.return_value = date(TAX_YEAR + 2, 1, 1)
    assert "out of date" in app.run().warning[0].value


def test_inputs_survive_other_pages_and_portfolio_saves():
    prices = pd.DataFrame({"Date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), "Adj Close": [100., 110., 99.]})
    with patch("utils.portfolio_data.load_daily_ticker_data", return_value=prices) as download, \
         patch("utils.portfolio_data.load_ticker_currency", return_value="USD"):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.switch_page(PAGE).run()
        download.assert_not_called()
        number(app, "income_needed").set_value(65_000).run()
        app.selectbox(key="retirement_state").set_value("NY").run()
        app.radio(key="retirement_household").set_value("A married couple").run()
        number(app, "spouse_age").set_value(35).run()
        before = metrics(app)
        app.switch_page("pages/4_🖩_Portfolio_Analysis.py").run()
        app.button[0].click().run()
        assert app.success
        app.switch_page(PAGE).run()
        assert number(app, "income_needed").value == 65_000 and app.selectbox(key="retirement_state").value == "NY"
        assert app.radio(key="retirement_household").value == "A married couple" and number(app, "spouse_age").value == 35
        assert metrics(app) == before
