"""Earliest retirement age from savings, income needs, Social Security, and taxes."""

import streamlit as st

from utils.retirement_ui import render_retirement_calculator


st.set_page_config(page_title="Retirement calculator", page_icon="🌅", layout="wide")
st.title("🌅 Retirement calculator")
st.markdown("Estimate the earliest age you could stop working, allowing for uncertain markets, Social Security, and income tax. All amounts are in today's dollars.")
render_retirement_calculator()
