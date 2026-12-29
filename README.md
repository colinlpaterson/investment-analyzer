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
| Retirement Calculator | Estimates the earliest age you could retire under the market, spending, Social Security, and tax assumptions you choose |

Every page exports CSV files. The two portfolio pages share one saved portfolio, which lasts
until the browser session ends.

## Run it locally

With Python 3.10 or later:

```bash
git clone https://github.com/colinlpaterson/investment-analyzer.git
cd investment-analyzer
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. Activate it again
in each new terminal.

To update a copy you already have, activate the environment in the project folder and run:

```bash
git pull
python -m pip install -r requirements.txt
```

## Methods

Each page explains its calculations in an expandable section. The main choices and defaults:

- **Returns:** prices come from Yahoo Finance. Price return uses split-adjusted close. Total
  return uses adjusted close, which stands in for reinvested dividends. The portfolio pages
  use total return only.
- **Year to date:** completed months only. In January, Ticker Comparison compares the previous
  two full years.
- **Portfolio data:** holdings must share a currency and trading days. A gap in the prices
  stops the analysis; nothing is filled in.
- **Performance:** volatility, Sharpe, and Sortino use daily returns, annualized over 252
  trading days.
- **Optimization:** minimum-volatility and maximum-Sharpe weights, long-only and fully
  invested, from mean daily returns and Ledoit–Wolf covariance over the full history. A
  held-out test picks separate weights from the first 70% and measures those on the rest.
- **Simulation:** 5,000 scenarios built from random 21-day blocks of past returns, with the
  same dates used for every holding.
- **Retirement:** 5,000 random market scenarios with an assumed 6% compound yearly return,
  including 3% inflation, and 11% volatility, which is close to the history of 60% US stocks
  and 40% bonds. The answer is the first age at which savings and Social Security cover
  spending and income tax to the end of the plan in 90% of scenarios. Months are drawn
  independently, so long slumps are rare. A sensitivity table shows how the answer changes
  with return, inflation, spending, and a poor start to retirement.

Trading costs and currency conversion are not modeled. Only the retirement calculator
estimates taxes. It leaves out required minimum distributions, the early-withdrawal tax,
Medicare premium surcharges, county and city income tax, and changes after a spouse dies.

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
3. Recreate `tests/tax_reference.csv` with `tests/make_tax_reference.py`, and run the tests.
4. Update the benefit-cut figures in the Social Security help text (`utils/retirement_ui.py`)
   from the latest [Trustees report](https://www.ssa.gov/oact/TR/2026/II_E_conclu.html).

Most state figures come from [PolicyEngine-US](https://github.com/PolicyEngine/policyengine-us)
2.273.0 (figures only, no code). `tests/tax_reference.csv` holds that calculator's 2026 results
for 284 sample retired households in every state and DC, and the tests compare the app with
them. The state tax estimates differ by no more than 0.5% of income in 99% of about 14,100
cases. That is $500 on an income of $100,000, not 0.5% of the tax. Most larger differences are
at incomes of $30,000 or less or long-term gains of $200,000 or more. The comparison leaves out
378 cases, at some ages in DC, Michigan, and Rhode Island, where the app follows a different
rule on purpose.

## License

[MIT](LICENSE) © Colin Paterson
