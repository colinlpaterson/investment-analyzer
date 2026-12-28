"""Retirement charts using the app's existing Plotly chart library."""

import pandas as pd
import plotly.graph_objects as go


BLUE = "#2f86d6"  # Readable on both the light and dark themes.


def chance_chart(chances: pd.Series, confidence: float, marked_ages: dict[str, int]) -> go.Figure:
    """Chance of success by retirement age, with a labeled marker for each age of interest.

    The first label sits above the rising line and any second one below it, so they never overlap.
    """
    figure = go.Figure(go.Scatter(
        x=chances.index, y=chances, mode="lines", line={"width": 2.5, "color": BLUE}, name="Chance of success",
        hovertemplate="Retire at %{x}<br>%{y:.1%} of scenarios work<extra></extra>",
    ))
    # On a phone this label spans about a third of the line, so it goes on the left wherever the curve is still well below it there.
    side = "left" if chances.iloc[len(chances) // 3] < confidence - .1 else "right"
    figure.add_hline(y=confidence, line={"dash": "dash", "width": 1, "color": "gray"},
                     annotation_text=f"{confidence:.0%} confidence", annotation_position=f"bottom {side}")
    for position, (label, age) in enumerate(marked_ages.items()):
        above = position == 0 and age >= chances.index[0] + 5  # Text to the left of the first ages would cover the axis.
        figure.add_trace(go.Scatter(
            x=[age], y=[chances[age]], mode="markers+text", marker={"size": 11, "color": BLUE}, name=label, hoverinfo="skip",
            text=[f"{label}: {age}"], textposition="top left" if above else "bottom right", cliponaxis=False,
        ))
    figure.update_layout(height=360, showlegend=False, xaxis_title="Retirement age", yaxis_title="Scenarios that work",
                         yaxis={"tickformat": ".0%", "range": [0, 1.04]}, margin={"l": 10, "r": 10, "t": 25, "b": 10})
    return figure


def balance_chart(balances: pd.DataFrame, retirement_age: int) -> go.Figure:
    """Percentile bands of savings by age, with the retirement age marked."""
    figure = go.Figure()
    for lower, upper, name, color in [
        ("10th percentile", "90th percentile", "10th–90th percentile", "rgba(55,126,184,0.18)"),
        ("25th percentile", "75th percentile", "25th–75th percentile", "rgba(55,126,184,0.30)"),
    ]:
        figure.add_trace(go.Scatter(x=balances.index, y=balances[lower], mode="lines", line={"width": 0},
                                    showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=balances.index, y=balances[upper], mode="lines", line={"width": 0},
                                    fill="tonexty", fillcolor=color, name=name, hoverinfo="skip"))
    figure.add_trace(go.Scatter(
        x=balances.index, y=balances["Median"], mode="lines", name="Median", line={"width": 2.5, "color": BLUE},
        customdata=balances[["10th percentile", "90th percentile"]],
        hovertemplate="Age %{x}<br>Median: $%{y:,.0f}<br>10th percentile: $%{customdata[0]:,.0f}<br>90th percentile: $%{customdata[1]:,.0f}<extra></extra>",
    ))
    figure.add_vline(x=retirement_age, line={"dash": "dash", "width": 1, "color": "gray"},
                     annotation_text=f"Retire at {retirement_age}", annotation_position="bottom right")
    figure.update_layout(height=420, xaxis_title="Age", yaxis_title="Savings (future dollars)", yaxis_tickformat="$,.0f",
                         legend={"orientation": "h", "yanchor": "bottom", "y": 1.02}, margin={"l": 10, "r": 10, "t": 25, "b": 10})
    return figure
