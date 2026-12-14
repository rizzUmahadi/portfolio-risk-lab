"""Presentation helpers for the Streamlit app: styling, formatting, charts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Categorical palette in a fixed, colorblind-checked order, plus semantic roles.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
LOSS, GAIN, NEUTRAL = "#ec4647", "#257de0", "#9c9c9c"
DIVERGING = [[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]]
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}

CSS = """
<style>
section[data-testid="stSidebar"] { min-width: 360px; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1 { font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0 !important; }
div[data-testid="stMetric"] {
    background: var(--secondary-background-color, #f4f6fa);
    border: 1px solid rgba(128,128,128,0.18); border-radius: 12px; padding: 14px 16px;
    min-height: 122px;
}
div[data-testid="stMetricLabel"] p { font-size: 0.82rem; opacity: 0.8; }
div[data-testid="stMetricValue"] { font-size: 1.65rem; }
.subtitle { opacity: 0.72; font-size: 1.02rem; margin: 0.2rem 0 0.6rem 0; }
.pill { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.8rem;
        margin-right: 6px; border: 1px solid rgba(128,128,128,0.3); }
.pill.live { background: rgba(0,138,23,0.10); border-color: rgba(0,138,23,0.45); }
.pill.sample { background: rgba(242,166,0,0.14); border-color: rgba(242,166,0,0.55); }
.insight { padding: 8px 12px; border-radius: 8px; margin-bottom: 6px;
           border-left: 4px solid #9c9c9c; background: rgba(128,128,128,0.07); }
.insight.high { border-left-color: #ec4647; }
.insight.medium { border-left-color: #f2a600; }
.insight.info { border-left-color: #257de0; }
.section-note { opacity: 0.72; font-size: 0.9rem; margin-top: -0.4rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ formatting

def pct(x, d: int = 1) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{d}%}"


def usd(x) -> str:
    if x is None or pd.isna(x):
        return "n/a"
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def md_usd(x) -> str:
    """usd() for Markdown text: escapes $ so two amounts in one sentence aren't read as LaTeX."""
    return usd(x).replace("$", "\\$")


def usd_signed(x) -> str:
    return usd(x) if x < 0 else "+" + usd(x)


def fmt(spec: str):
    """NaN-safe formatter for pandas Styler (st.dataframe ignores na_rep)."""
    return lambda v: "–" if v is None or pd.isna(v) else spec.format(v)


def text_table(df: pd.DataFrame, formats: dict) -> tuple[pd.DataFrame, dict]:
    """Pre-format numeric columns as right-aligned text with "–" for missing values.

    st.dataframe prints missing numbers as "None", which reads like a bug in a
    finance table. Returns (display frame, column_config) for st.dataframe."""
    out = df.copy().astype(object)
    cfg = {}
    for col, f in formats.items():
        if col in out:
            fn = f if callable(f) else fmt(f)
            out[col] = [fn(v) for v in df[col]]
            cfg[col] = st.column_config.TextColumn(alignment="right")
    return out, cfg


def num(x, d: int = 2) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.{d}f}"


# ---------------------------------------------------------------------- charts

def style_fig(fig: go.Figure, height: int = 360, title: str | None = None,
              hover: str = "x unified") -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=44 if title or fig.layout.title.text else 12, b=8),
        legend=dict(orientation="h", y=-0.14, x=0), hovermode=hover,
        font=dict(size=13), title=dict(text=title, x=0, xanchor="left", font=dict(size=15))
        if title else fig.layout.title,
        hoverlabel=dict(namelength=-1),
    )
    fig.update_xaxes(showgrid=False, showspikes=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zerolinecolor="rgba(128,128,128,0.45)")
    return fig


def show(fig: go.Figure, container=st) -> None:
    container.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)


def insight_box(items: list[tuple[str, str]]) -> None:
    if not items:
        st.markdown('<div class="insight info">No red flags at these settings.</div>',
                    unsafe_allow_html=True)
        return
    import html as html_lib
    import re
    bold = re.compile(r"[*][*](.+?)[*][*]")
    parts = []
    for sev, text in items:
        body = bold.sub(r"<b>\1</b>", html_lib.escape(text))
        parts.append(f'<div class="insight {sev}">{body}</div>')
    html = "".join(parts)
    st.markdown(html, unsafe_allow_html=True)
