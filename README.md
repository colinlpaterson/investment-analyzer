# Investment Analyzer

A Streamlit app for comparing stocks and ETFs, analyzing portfolios, and planning retirement.
For education only, not financial advice.

**[Open the live app](https://investment-analyzer-portfolios.streamlit.app/)** (hosted on
Streamlit Community Cloud, updated from `main`)

| Page | What it does |
|---|---|
| Ticker Comparison | Compares the year-to-date returns of 2–5 tickers with the same months a year earlier |
| Historical YTD | Compares a ticker's year-to-date return with past years |
| Correlation Analysis | Shows how closely 2–10 tickers move together, or how that changes over time for one pair |
| Portfolio Analysis | Backtests a portfolio, shows where its risk comes from, and optimizes its weights within limits you set |
| Portfolio Simulation | Simulates a portfolio's future value with monthly contributions and rebalancing |
| Retirement Calculator | Finds the earliest age you could retire, with inflation, Social Security, and federal and state income tax |

Every page exports CSV files. The two portfolio pages share one saved portfolio, which lasts
until the browser session ends.

## Run it locally

With Python 3.10 or later:

```bash
git clone https://github.com/colinlpaterson/investment-analyzer.git
cd investment-analyzer
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Methods

Each page explains its calculations in an expandable section. The main choices and defaults:

- **Returns:** prices come from Yahoo Finance. Price return uses split-adjusted close. Total
  return uses adjusted close, which stands in for reinvested dividends. The portfolio pages
  use total return only.
- **Portfolio data:** holdings must share a currency and trading days. A gap in the prices
  stops the analysis; nothing is filled in.
- **Performance:** volatility, Sharpe, and Sortino use daily returns, annualized over 252
  trading days.
- **Optimization:** minimum-volatility and maximum-Sharpe weights, long-only and fully
  invested, from mean daily returns and Ledoit–Wolf covariance. A held-out test picks weights
  on the first 70% of the history and measures them on the rest.
- **Simulation:** 5,000 scenarios built from random 21-day blocks of past returns, with the
  same dates used for every holding.
- **Retirement:** 5,000 random market scenarios with an assumed 6% yearly return, including 3%
  inflation, and 11% volatility, which is close to the history of 60% US stocks and 40% bonds.
  The answer is the first age at which savings and Social Security cover spending and taxes
  to the end of the plan in 90% of scenarios.

Trading costs and currency conversion are not modeled. Only the retirement calculator
estimates taxes.

## Code

`app.py` is the landing page, `pages/` has one file per page, and `utils/` does the work:

| Used for | Files in `utils/` |
|---|---|
| Yahoo Finance downloads | `data_fetcher.py` |
| First three pages | `ytd_analysis.py`, `multi_ticker_analysis.py`, `correlation_analysis.py`, `chart_builder.py` |
| Portfolio pages | `portfolio*.py` |
| Retirement calculator | `retirement*.py`, `social_security.py`, `income_tax.py`, `tax_tables.py` |

Files ending in `_ui` build a page and files ending in `_charts` draw its charts, which keeps
them apart from the calculations.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests need no network. They compare calculations with results worked out another way, such
as known two-asset portfolios, the annuity formula, and another tax calculator. GitHub Actions
runs them on every push and pull request, with the oldest supported and the latest dependencies.

## Updating the tax tables

`utils/tax_tables.py` holds one year of federal and state income tax rules. The app names that
year and warns once the rules are two years old. To update them:

1. Change `TAX_YEAR` and the federal amounts. The IRS publishes new amounts each autumn
   ([2026](https://www.irs.gov/pub/irs-drop/rp-25-32.pdf)).
2. Change the states with new rules, and the estimated amounts listed at the top of the file.
3. Replace the expected amounts in `tests/test_income_tax.py` with results from another
   calculator, such as [PolicyEngine](https://policyengine.org/us), and run the tests.
4. Update the benefit-cut figures in the Social Security help text (`utils/retirement_ui.py`)
   from the latest [Trustees report](https://www.ssa.gov/oact/TR/2026/II_E_conclu.html).

Most state figures come from [PolicyEngine-US](https://github.com/PolicyEngine/policyengine-us)
2.273.0 (figures only, no code). As a check on the calculation, state tax for 8,160 sample
households was compared with PolicyEngine's: 99.7% differed by no more than 0.5% of income. DC,
Michigan, and Rhode Island were left out because their rules are handled differently here.

## License

[MIT](LICENSE) © Colin Paterson
