"""AdmitWise palette: ocean blue to emerald, with navy for emphasis and mist for surfaces."""
from __future__ import annotations

import streamlit as st

OCEAN = "#2E86C1"
NAVY = "#1F4E8C"
EMERALD = "#2A9D7C"
LEAF = "#8DBF5A"
MIST = "#E5EDF1"
SLATE = "#52838A"
INK = "#1B2B3A"

TIER_COLORS = {"reach": NAVY, "match": OCEAN, "safety": EMERALD}
SERIES = [NAVY, OCEAN, EMERALD, LEAF, SLATE]
BAND = "rgba(46,134,193,0.16)"  # forecast interval fill (ocean blue, light)

_CSS = f"""
<style>
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {MIST} 0%, #F3F8F6 100%); }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; }}
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div > div[data-testid="stVerticalBlock"]) {{
  box-shadow: 0 2px 10px rgba(31, 78, 140, 0.06);
}}
.aw-hero {{
  background: linear-gradient(115deg, {NAVY} 0%, {OCEAN} 55%, {EMERALD} 100%);
  color: #FFFFFF; border-radius: 18px; padding: 28px 32px; margin-bottom: 18px;
}}
.aw-hero h1 {{ color: #FFFFFF; margin: 0 0 6px 0; font-size: 2.3rem; }}
.aw-hero p {{ color: #EAF4F7; margin: 0; font-size: 1.05rem; }}
.aw-step {{ background: #FFFFFF; border: 1px solid {MIST}; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 2px 10px rgba(31, 78, 140, 0.06); height: 100%; }}
.aw-step .n {{ display: inline-block; width: 28px; height: 28px; border-radius: 50%; text-align: center;
  line-height: 28px; color: #FFFFFF; font-weight: 600; margin-bottom: 6px; }}
.aw-tier {{ display: inline-block; padding: 4px 14px; border-radius: 999px; color: #FFFFFF;
  font-weight: 600; font-size: 1.05rem; margin-bottom: 8px; }}
.aw-note {{ color: {SLATE}; font-size: 0.85rem; }}
</style>
"""


def apply() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def tier_badge(tier: str, count: int) -> None:
    color = TIER_COLORS.get(tier, OCEAN)
    st.markdown(f'<span class="aw-tier" style="background:{color}">{tier.title()} · {count}</span>',
                unsafe_allow_html=True)


def plot_layout(fig, height: int = 300, title: str | None = None):
    fig.update_layout(
        title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK), legend=dict(orientation="h", y=-0.22),
        xaxis=dict(gridcolor=MIST), yaxis=dict(gridcolor=MIST),
    )
    return fig
