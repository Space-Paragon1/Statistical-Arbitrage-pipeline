"""Public dashboard: ``streamlit run app/streamlit_app.py``."""

from __future__ import annotations

import sys
from pathlib import Path

# The host installs app/requirements.txt, not the package, so import sarb from src/.
_HERE = Path(__file__).resolve().parent
for _path in (_HERE, _HERE.parent / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import altair as alt
import demo_data as dd
import pandas as pd
import streamlit as st

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a8a"
REPO_URL = f"https://github.com/{dd.REPO}"

st.set_page_config(page_title="Statistical arbitrage research", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Loading the paper account...")
def paper_runs() -> tuple[pd.DataFrame, bool]:
    return dd.load_paper_runs()


@st.cache_data(max_entries=64)
def pair_prices(scenario: str, seed: int) -> pd.DataFrame:
    return dd.simulate_pair(scenario, seed)


def show(chart: alt.Chart | alt.LayerChart) -> None:
    st.altair_chart(chart)


def hline(value: float) -> alt.Chart:
    return (
        alt.Chart(pd.DataFrame({"y": [value]}))
        .mark_rule(color=GREY, strokeDash=[4, 4])
        .encode(y="y:Q")
    )


def two_lines(
    long: pd.DataFrame, x: alt.X, y: alt.Y, names: list[str], tooltip: list[alt.Tooltip]
) -> alt.Chart:
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=names, range=[BLUE, ORANGE]),
        legend=alt.Legend(title=None, orient="top"),
    )
    return alt.Chart(long).mark_line(strokeWidth=2).encode(x=x, y=y, color=colour, tooltip=tooltip)


def pairs_tab() -> None:
    st.subheader("Run a pairs backtest")
    st.write(
        "Buy the cheap stock and short the expensive one when their prices drift apart, "
        "then close when they come back. Prices here are **simulated**; the backtest is the "
        "project's real code, re-run each time you change a setting."
    )
    controls, results = st.columns([1, 3], gap="large")
    with controls:
        scenario = st.selectbox("Market", list(dd.SCENARIOS))
        st.caption(dd.SCENARIOS[scenario])
        entry = st.slider("Open a trade at z-score", 1.0, 3.0, 2.0, 0.1)
        exit_ = st.slider("Close it at z-score", 0.0, 0.9, 0.5, 0.1)
        cost = st.slider("Cost per side (bps)", 0.0, 20.0, 1.5, 0.5)
        hedge = st.radio(
            "Hedge ratio",
            ["ols", "kalman"],
            format_func={"ols": "Rolling regression", "kalman": "Kalman filter"}.get,
            horizontal=True,
        )
        seed = st.number_input("Random seed", 0, 9999, 7, help="A new seed is a new market.")

    bt, stats = dd.run_pair(pair_prices(scenario, int(seed)), entry, exit_, cost, hedge)
    with results:
        for col, (label, value) in zip(
            st.columns(4),
            {
                "Sharpe after costs": f"{stats['sharpe']:.2f}",
                "Return per year": f"{stats['cagr']:.1%}",
                "Worst drawdown": f"{stats['max_drawdown']:.1%}",
                "Trades": f"{dd.trade_count(bt)}",
            }.items(),
        ):
            col.metric(label, value)

        names = ["After costs", "Before costs"]
        growth = pd.DataFrame(
            {
                names[0]: (1 + bt["ret_net"]).cumprod(),
                names[1]: (1 + bt["ret_gross"]).cumprod(),
            }
        ).rename_axis("date")
        long = growth.reset_index().melt("date", var_name="series", value_name="value")
        st.markdown("**Growth of $1**")
        show(
            two_lines(
                long,
                alt.X("date:T", title=None),
                alt.Y(
                    "value:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format="$.2f")
                ),
                names,
                [
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("series:N", title="Series"),
                    alt.Tooltip("value:Q", title="Growth of $1", format="$.3f"),
                ],
            ).properties(height=260)
        )
        st.markdown("**Spread z-score, with the entry levels**")
        z = bt["z"].rename_axis("date").reset_index()
        line = (
            alt.Chart(z)
            .mark_line(strokeWidth=1.2, color=BLUE)
            .encode(
                x=alt.X("date:T", title=None),
                y=alt.Y("z:Q", title=None),
                tooltip=[
                    alt.Tooltip("date:T", title="Date"),
                    alt.Tooltip("z:Q", title="z-score", format=".2f"),
                ],
            )
        )
        show((line + hline(entry) + hline(-entry)).properties(height=200))
    st.info(
        "On real prices this did not work. KO/PEP, the textbook pair, had a Sharpe of **−0.49** "
        "over 2022–2024 (95% CI −1.61 to 0.75), data the pair was not selected on."
    )


def pca_tab() -> None:
    st.subheader("Does a published strategy survive trading costs?")
    st.write(
        "Avellaneda and Lee reported a Sharpe of 1.44 over 1997–2007. I re-ran their method on "
        "S&P 500 stocks, using the index members of each date. These are **saved results** from "
        "historical prices, because the full study takes several minutes."
    )
    controls, results = st.columns([1, 3], gap="large")
    with controls:
        variant = st.selectbox("Version", list(dd.VARIANTS), format_func=dd.VARIANTS.get)
        cost = st.slider("Trading cost per side (bps)", 0.0, 10.0, 5.0, 0.1)
        st.caption("The paper assumes 5 bps. One bp is 0.01% of the amount traded.")

    names = ["2010–2025", "2000–2007"]
    curves = {n: dd.cost_curve(n.replace("–", "_"))[variant] for n in names}
    row = dd.study_row(variant)
    now = dd.sharpe_at(curves[names[0]], cost)
    with results:
        a, b, c = st.columns(3)
        a.metric(f"Sharpe at {cost:.1f} bps, 2010–2025", f"{now:.2f}")
        b.metric("Break-even cost", f"{row['break_even_bps']:.1f} bps")
        c.metric("Capital traded per year", f"{row['ann_turnover']:.0f}x")
        long = pd.concat(
            [s.rename("sharpe").reset_index().assign(series=n) for n, s in curves.items()]
        )
        lines = two_lines(
            long,
            alt.X("cost_bps:Q", title="Cost per side (bps)"),
            alt.Y("sharpe:Q", title="Sharpe after costs"),
            names,
            [
                alt.Tooltip("series:N", title="Period"),
                alt.Tooltip("cost_bps:Q", title="Cost (bps)"),
                alt.Tooltip("sharpe:Q", title="Sharpe", format=".2f"),
            ],
        )
        at = pd.DataFrame({"cost_bps": [cost], "sharpe": [now]})
        dot = alt.Chart(at).mark_point(size=140, filled=True, color=BLUE, opacity=1)
        rule = alt.Chart(at).mark_rule(color=GREY).encode(x="cost_bps:Q")
        show(
            (hline(0) + rule + lines + dot.encode(x="cost_bps:Q", y="sharpe:Q")).properties(
                height=340
            )
        )
        if now > 0:
            st.write("At this cost the strategy still makes money before any other friction.")
        else:
            st.write("At this cost the strategy loses money.")
    st.caption(
        "All results fill at the next day's open. Values between the study's computed cost levels "
        "are interpolated. Method and limitations: "
        f"[research note]({REPO_URL}/blob/main/docs/research_note.md)."
    )


def paper_tab() -> None:
    st.subheader("The strategy running forward, day by day")
    runs, live = paper_runs()
    last = runs.iloc[-1]
    st.write(
        "A scheduled job runs the PCA strategy after each trading day, on real market prices and "
        "a **simulated \\$1M account**. No real money is involved. It uses the backtest's own "
        "code. The version running is the one my pre-registered test selected, which trades less "
        "often than the paper's."
    )
    if not live:
        st.warning(f"Couldn't reach GitHub, so this is a saved copy up to {last['date']:%d %B %Y}.")
    a, b, c, d = st.columns(4)
    a.metric("Account value", f"${last['equity']:,.0f}")
    b.metric("Return since start", f"{last['equity'] / runs['equity'].iloc[0] - 1:+.2%}")
    c.metric("Daily runs", len(runs))
    d.metric("Latest run", f"{last['date']:%d %b %Y}")

    st.markdown("**Account value**")
    show(
        alt.Chart(runs)
        .mark_line(strokeWidth=2, color=BLUE, point=alt.OverlayMarkDef(size=60, color=BLUE))
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b", tickCount=8)),
            y=alt.Y(
                "equity:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(format="$,.0f")
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("equity:Q", title="Account value", format="$,.0f"),
                alt.Tooltip("orders:Q", title="Orders"),
            ],
        )
        .properties(height=280)
    )
    st.caption(
        "The axis doesn't start at zero, so small moves look large. A few weeks is far too short "
        "to judge the strategy; this shows that the system runs."
    )
    table = runs.iloc[::-1].assign(
        date=lambda d: d["date"].dt.strftime("%Y-%m-%d"),
        risk=lambda d: d["checks_passed"].astype(str) + " of " + d["checks"].astype(str),
    )
    st.dataframe(
        table[["date", "status", "equity", "orders", "long", "short", "risk"]],
        hide_index=True,
        column_config={
            "date": "Date",
            "status": "Status",
            "equity": st.column_config.NumberColumn("Account value", format="$%.0f"),
            "orders": "Orders",
            "long": "Long signals",
            "short": "Short signals",
            "risk": "Risk checks passed",
        },
    )


st.title("Statistical arbitrage: does the edge survive honest testing?")
st.write(
    "Two well-known trading strategies, tested with realistic costs and no peeking at the future. "
    f"Neither shows a reliable profit. [Code and full results]({REPO_URL})"
)
tabs = st.tabs(["Pairs backtest", "PCA study", "Paper account"])
for tab, render in zip(tabs, (pairs_tab, pca_tab, paper_tab)):
    with tab:
        render()
st.caption("A research project, not investment advice.")
