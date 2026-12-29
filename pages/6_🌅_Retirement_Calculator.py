"""Earliest retirement age from savings, income needs, Social Security, and taxes."""

import streamlit as st

from utils.retirement_ui import render_retirement_calculator


st.set_page_config(page_title="Retirement calculator", page_icon="🌅", layout="wide")
st.title("🌅 Retirement calculator")
st.markdown("Estimate the earliest age you could stop working under your assumptions about markets, inflation, Social Security, and income tax. "
            "Enter amounts in today's dollars. The yearly plan shows them in future dollars, with inflation added.")
render_retirement_calculator()
