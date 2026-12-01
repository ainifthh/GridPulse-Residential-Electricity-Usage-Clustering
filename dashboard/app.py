"""
dashboard/app.py
---------------------------------------------------------------
Residential Electricity Usage Optimization Dashboard

RUN LOCALLY:
    cd fyp_project
    streamlit run dashboard/app.py

Reads:
    outputs/final_household_profiles.csv
    outputs/cluster_evaluation.csv

Re-run the pipeline (00->05) and refresh the browser tab to see
updated results — no code changes needed.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Residential Electricity Usage Optimization Dashboard",
    page_icon="⚡",
    layout="wide",
    # "auto" lets Streamlit decide per device: expanded on a desktop-width
    # screen, collapsed behind the icon on a phone/tablet so the sidebar
    # doesn't open on top of the dashboard on a small screen.
    initial_sidebar_state="auto",
)

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
DATA_PATH = OUT_DIR / "final_household_profiles.csv"
EVAL_PATH = OUT_DIR / "cluster_evaluation.csv"

FEATURE_COLS = [
    "peak_hour_usage", "offpeak_usage", "daily_load_variance", "morning_to_evening_ratio"
]
FEATURE_LABELS = {
    "peak_hour_usage": "Peak-hour usage",
    "offpeak_usage": "Off-peak usage",
    "daily_load_variance": "Daily load variance",
    "morning_to_evening_ratio": "Morning-to-evening ratio",
    "avg_daily_kWh": "Avg daily kWh",
}

STEADY = "Steady Low Users"
MORNING = "High-Variability Users"
SKY = "#3B8FE0"
DEEP = "#0B3A66"
ARCHETYPE_COLORS = {STEADY: SKY, MORNING: DEEP}
ACORN_COLORS = {
    "Affluent": "#0B3A66",
    "Comfortable": "#2F7FD1",
    "Adversity": "#8FC1F0",
    "ACORN-U": "#C3CCD8",
}
NAVY = "#0A2342"
PRIMARY = "#1F5FA8"
INK = "#1B2430"
MUTED = "#65707D"
SURFACE = "#EEF3F9"
BORDER = "#DCE5F0"

PLOTLY_TEMPLATE = "plotly_white"
FONT_FAMILY = "Segoe UI, -apple-system, Helvetica, Arial, sans-serif"

# Shared chart config: hides the cluttered desktop toolbar on touch
# screens and lets each chart resize with its container (window resize,
# device rotation, or the sidebar collapsing) without a full rerun.
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

# ------------------------------------------------------------------
# Theme / CSS
# ------------------------------------------------------------------
CUSTOM_CSS = f"""
<style>
html, body, [class*="css"] {{ font-family: {FONT_FAMILY}; }}
.stApp {{ background: #EEF3F9; }}
.block-container {{ padding-top: 1rem; padding-left: 2rem; padding-right: 2rem; max-width: 1440px; }}
div[data-testid="stDecoration"], .stAppDeployButton {{ display: none; }}
header[data-testid="stHeader"] {{ background: transparent; }}

/* Top banner */
.hero {{
    background: linear-gradient(110deg, {NAVY} 0%, #0F3B6E 55%, {PRIMARY} 100%);
    border-radius: 16px; padding: 1.1rem 1.6rem; color: white; margin-bottom: 1rem;
    box-shadow: 0 10px 28px rgba(10,35,66,0.22);
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.8rem;
}}
.hero h1 {{ margin: 0; font-size: 1.5rem; font-weight: 750; letter-spacing: -0.01em; color: white; padding: 0; }}
.hero p {{ margin: 0.25rem 0 0 0; color: #BBD6F2; font-size: 0.84rem; }}
.profile {{
    display: flex; align-items: center; gap: 0.7rem;
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.22);
    border-radius: 999px; padding: 0.35rem 1rem 0.35rem 0.4rem;
}}
.profile .avatar {{
    width: 38px; height: 38px; border-radius: 50%; background: linear-gradient(135deg,#6DB3F2,#2F7FD1);
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.85rem;
    color: white; border: 2px solid rgba(255,255,255,0.7);
}}
.profile .pname {{ font-weight: 700; font-size: 0.85rem; letter-spacing: 0.04em; line-height: 1.1; }}
.profile .prole {{ font-size: 0.68rem; color: #BBD6F2; }}

/* KPI tiles */
div[data-testid="stMetric"] {{
    background: white; border: 1px solid {BORDER}; border-top: 3px solid {PRIMARY};
    border-radius: 12px; padding: 0.8rem 1rem 0.65rem 1rem;
    box-shadow: 0 2px 8px rgba(10,35,66,0.06);
}}
div[data-testid="stMetricLabel"] {{ color: {MUTED}; font-size: 0.8rem; font-weight: 600; }}
div[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 750; }}

/* Chart panels */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    border-radius: 14px !important; border-color: {BORDER} !important; background: white;
    box-shadow: 0 2px 8px rgba(10,35,66,0.05);
}}
.panel-title {{
    font-weight: 700; color: {NAVY}; font-size: 0.95rem; margin-bottom: 0.35rem;
    padding-left: 0.55rem; border-left: 3px solid {PRIMARY};
}}
.panel-caption {{ color: {MUTED}; font-size: 0.78rem; margin-bottom: 0.5rem; }}

/* Callouts */
.insight-box {{
    background: #EAF2FC; border-radius: 8px; padding: 0.6rem 0.9rem;
    border-left: 3px solid {SKY}; margin-bottom: 0.5rem; color: #2A4A6B; font-size: 0.82rem;
}}
.caution-box {{
    background: #E3E9F1; border-radius: 8px; padding: 0.6rem 0.9rem;
    border-left: 3px solid {DEEP}; color: #2A4A6B; font-size: 0.82rem; margin-bottom: 0.5rem;
}}
.highlight-box {{
    background: #EAF2FC; border-radius: 8px; padding: 0.6rem 0.9rem;
    border-left: 3px solid {PRIMARY}; color: #2A4A6B; font-size: 0.82rem;
}}

/* Planner cards */
.plan-card {{
    background: var(--accent-tint, white); border: 1px solid var(--accent, {BORDER});
    border-left: 4px solid var(--accent, {BORDER}); border-radius: 10px;
    padding: 0.8rem 0.9rem; height: 100%;
}}
.plan-card .kicker {{
    font-size: 0.68rem; font-weight: 700; color: var(--accent, {MUTED}); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 0.35rem;
}}
.plan-card p {{ margin: 0; color: {INK}; font-size: 0.85rem; line-height: 1.5; }}

/* Guide cards */
.guide-card {{
    background: white; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 0.85rem 0.95rem; height: 100%; box-shadow: 0 2px 8px rgba(10,35,66,0.05);
}}
.guide-card .icon {{ font-size: 0.8rem; font-weight: 800; color: {PRIMARY}; letter-spacing: 0.08em; }}
.guide-card h5 {{ margin: 0.3rem 0 0.15rem 0; color: {NAVY}; font-size: 0.92rem; }}
.guide-card p {{ margin: 0; color: {MUTED}; font-size: 0.78rem; line-height: 1.35; }}

/* ---------------- Sidebar (dark blue menu) ---------------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, {NAVY} 0%, #0D2D56 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}}
section[data-testid="stSidebar"] * {{ color: #DCE9F8; }}
.sidebar-logo {{ display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 1rem 0; }}
.sidebar-logo .wordmark {{ font-size: 1.1rem; font-weight: 800; color: white !important; line-height: 1.1; }}
.sidebar-logo .tagline {{ font-size: 0.62rem; font-weight: 600; color: #8FB4DC !important; letter-spacing: 0.08em; }}
.side-label {{
    font-size: 0.68rem; font-weight: 700; color: #7FA6D1 !important; text-transform: uppercase;
    letter-spacing: 0.1em; margin: 0.9rem 0 0.4rem 0;
}}
.filter-label {{
    font-size: 0.7rem; font-weight: 700; color: #9CC0E6 !important; margin: 0 0 0.3rem 0;
    text-transform: uppercase; letter-spacing: 0.06em;
}}
/* menu: radio group rendered as nav items */
section[data-testid="stSidebar"] div[data-testid="stRadioGroup"] {{ gap: 0.2rem; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] {{
    width: 100%; padding: 0.55rem 0.8rem; border-radius: 10px; cursor: pointer;
    border-left: 3px solid transparent; transition: background .15s;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover {{ background: rgba(255,255,255,0.07); }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] p {{ font-size: 0.9rem; font-weight: 600; color: #DCE9F8 !important; }}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] {{
    background: linear-gradient(90deg, rgba(59,143,224,0.40), rgba(59,143,224,0.10));
    border-left: 3px solid #6DB3F2;
}}
section[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p {{ color: white !important; }}
/* filter boxes and buttons */
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.12) !important;
    box-shadow: none; padding: 0.15rem; margin-bottom: 0.6rem;
}}
section[data-testid="stSidebar"] button[kind="secondary"] {{
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.18);
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover {{ background: rgba(255,255,255,0.16); }}
section[data-testid="stSidebar"] button p {{ color: white !important; }}
span[data-baseweb="tag"] {{ background-color: {PRIMARY} !important; }}
span[data-baseweb="tag"] * {{ color: white !important; }}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{ background: rgba(255,255,255,0.95); }}
section[data-testid="stSidebar"] div[data-baseweb="select"] * {{ color: {INK}; }}
section[data-testid="stSidebar"] span[data-baseweb="tag"] * {{ color: white; }}
.chip {{
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.16); border-radius: 999px;
    padding: 0.26rem 0.7rem; font-size: 0.78rem; font-weight: 600; color: #DCE9F8 !important;
    margin-right: 0.4rem; margin-bottom: 0.3rem;
}}
.dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; border: 1px solid rgba(255,255,255,0.6); }}
hr {{ margin: 0.7rem 0; }}

/* ---------------- Responsive ---------------- */
@media (max-width: 768px) {{
    .block-container {{ padding: 0.9rem 0.8rem !important; max-width: 100% !important; }}
    div[data-testid="stHorizontalBlock"] {{ flex-wrap: wrap !important; row-gap: 0.7rem !important; }}
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"],
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
        flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important;
    }}
    .hero {{ padding: 0.9rem 1rem; border-radius: 12px; }}
    .hero h1 {{ font-size: 1.1rem; line-height: 1.3; }}
    .hero p {{ font-size: 0.76rem; }}
    div[data-testid="stMetric"] {{ padding: 0.65rem 0.85rem 0.5rem 0.85rem; }}
    div[data-testid="stMetricValue"] {{ font-size: 1.25rem; }}
    .insight-box, .caution-box, .highlight-box {{ padding: 0.7rem 0.85rem; font-size: 0.82rem; }}
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {{ overflow-x: auto !important; }}
}}
@media (max-width: 480px) {{
    .hero h1 {{ font-size: 1rem; }}
    div[data-testid="stMetricValue"] {{ font-size: 1.1rem; }}
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def px_theme(fig, title=None, height=None):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        font=dict(family=FONT_FAMILY, color=INK, size=13),
        title=dict(text=title, font=dict(size=14, color=INK, weight=600)) if title else None,
        margin=dict(l=10, r=10, t=40 if title else 15, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", y=-0.2, x=0),
    )
    if height:
        fig.update_layout(height=height)
    return fig


def panel_header(title, caption=None):
    st.markdown(f"<div class='panel-title'>{title}</div>", unsafe_allow_html=True)
    if caption:
        st.markdown(f"<div class='panel-caption'>{caption}</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    ahc_map = {0: MORNING, 1: STEADY}
    df["ahc_archetype"] = df["cluster_AHC"].map(ahc_map)
    # The source CSV still carries the earlier label, so it is renamed here.
    df["archetype"] = df["archetype"].replace({"Morning-Heavy Users": MORNING})
    return df


@st.cache_data
def load_eval():
    return pd.read_csv(EVAL_PATH)


if not DATA_PATH.exists():
    st.error(f"Data file not found at {DATA_PATH}. Run the data pipeline first.")
    st.stop()

df_all = load_data()
eval_df = load_eval()

# ------------------------------------------------------------------
# Sidebar: navigation menu and filters
# ------------------------------------------------------------------
PAGES = ["Overview", "Usage Patterns", "Cluster Profiles", "Model Evaluation", "Socioeconomic Insights"]

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-logo">
          <svg width="40" height="40" viewBox="0 0 48 48" fill="none">
            <path d="M24 5 L43 21 V41 H29 V27 H19 V41 H5 V21 Z"
                  stroke="#FFFFFF" stroke-width="2.6" stroke-linejoin="round" fill="rgba(255,255,255,0.08)"/>
            <circle cx="24" cy="23" r="8.5" fill="#F5A04A"/>
            <path d="M25.5 17 L20.5 25 H24 L22.5 30.5 L29 21.5 H25.5 Z" fill="#FFF3E3"/>
            <path d="M4 44 Q24 38 44 44" stroke="#6DB3F2" stroke-width="3" stroke-linecap="round" fill="none"/>
          </svg>
          <div>
            <div class="wordmark">GridPulse</div>
            <div class="tagline">USAGE ANALYTICS</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div class='side-label'>Menu</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")

    st.markdown("<div class='side-label'>Filters</div>", unsafe_allow_html=True)

    acorn_options = sorted(df_all["Acorn_grouped"].dropna().unique())
    archetype_options = [STEADY, MORNING]

    if "acorn_filter" not in st.session_state:
        st.session_state["acorn_filter"] = acorn_options
    if "archetype_filter" not in st.session_state:
        st.session_state["archetype_filter"] = archetype_options

    b1, b2 = st.columns(2)
    with b1:
        if st.button("Select all", use_container_width=True):
            st.session_state["acorn_filter"] = acorn_options
            st.session_state["archetype_filter"] = archetype_options
            st.rerun()
    with b2:
        if st.button("Reset", use_container_width=True):
            st.session_state["acorn_filter"] = acorn_options
            st.session_state["archetype_filter"] = archetype_options
            st.rerun()

    st.write("")
    with st.container(border=True):
        st.markdown("<div class='filter-label'>Household archetype</div>", unsafe_allow_html=True)
        selected_archetype = st.multiselect(
            "Household archetype", options=archetype_options,
            default=st.session_state["archetype_filter"],
            key="archetype_filter", label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown("<div class='filter-label'>Socioeconomic status (ACORN)</div>", unsafe_allow_html=True)
        selected_acorn = st.multiselect(
            "ACORN group", options=acorn_options,
            default=st.session_state["acorn_filter"],
            key="acorn_filter", label_visibility="collapsed",
        )

    with st.container(border=True):
        st.markdown("<div class='filter-label'>Legend</div>", unsafe_allow_html=True)
        st.markdown(
            f"<span class='chip'><span class='dot' style='background:{SKY}'></span>{STEADY}</span>"
            f"<span class='chip'><span class='dot' style='background:{DEEP}'></span>{MORNING}</span>",
            unsafe_allow_html=True,
        )

    st.caption("500 households · London smart-meter data")

selected_archetype = selected_archetype or archetype_options
selected_acorn = selected_acorn or acorn_options

filtered = df_all[
    df_all["Acorn_grouped"].isin(selected_acorn)
    & df_all["archetype"].isin(selected_archetype)
]

# ------------------------------------------------------------------
# Top banner with user profile
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div>
        <h1>Residential Electricity Usage Optimization Dashboard</h1>
        <p>A clustering based analysis of household electricity usage and socioeconomic status.</p>
      </div>
      <div class="profile">
        <div class="avatar">AF</div>
        <div>
          <div class="pname">AINI FATIHAH</div>
          <div class="prole">Final Year Project</div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No households match the current filters. Try widening your selection in the sidebar.")
    st.stop()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Households", f"{len(filtered):,}", f"of {len(df_all)}")
k2.metric("Steady Low Users", f"{(filtered['archetype']==STEADY).sum():,}")
k3.metric("High-Variability Users", f"{(filtered['archetype']==MORNING).sum():,}")
k4.metric("Avg daily kWh", f"{filtered['avg_daily_kWh'].mean():.2f}")
k5.metric("Avg peak-hour usage", f"{filtered['peak_hour_usage'].mean():.2f}")

st.write("")

# ==================================================================
# TAB 1 — OVERVIEW (of the dashboard itself)
# ==================================================================
if page == "Overview":
    st.caption("An overview of household usage archetypes and their socioeconomic profile.")

    g1, g2, g3, g4 = st.columns(4)
    guide_cards = [
        ("01", "Usage Patterns", "Raw consumption, before grouping."),
        ("02", "Cluster Profiles", "Meet the two archetypes."),
        ("03", "Model Evaluation", "Which algorithm fit best."),
        ("04", "Socioeconomic Insights", "Usage vs. socioeconomic status."),
    ]
    for col, (icon, title, desc) in zip([g1, g2, g3, g4], guide_cards):
        col.markdown(
            f"<div class='guide-card'><div class='icon'>{icon}</div>"
            f"<h5>{title}</h5><p>{desc}</p></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    hierarchy_cols = ["archetype", "Acorn_grouped"]
    hier_df = (
        filtered.groupby(hierarchy_cols, observed=True)
        .size().reset_index(name="count")
    )
    hier_df = hier_df[hier_df["count"] > 0]

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            panel_header("Household Archetype by Socioeconomic Status", "Click a segment to explore it further, click the centre to return.")
            fig_sun = px.sunburst(
                hier_df, path=hierarchy_cols, values="count",
                color="archetype", color_discrete_map=ARCHETYPE_COLORS,
            )
            fig_sun.update_traces(
                textinfo="label+percent parent",
                insidetextfont=dict(color="white", size=11),
            )
            fig_sun = px_theme(fig_sun, height=360)
            st.plotly_chart(fig_sun, use_container_width=True, config=PLOTLY_CONFIG)

    with right:
        with st.container(border=True):
            panel_header("Consumption Characteristics by Archetype")
            focus = st.selectbox(
                "Inspect a group", ["All households", STEADY, MORNING], key="focus_cluster",
                label_visibility="collapsed",
            )
            subset = filtered if focus == "All households" else filtered[filtered["archetype"] == focus]

            if subset.empty:
                st.info("No households in this group for the current filters.")
            else:
                fc1, fc2, fc3 = st.columns(3)
                fc1.metric("Households", f"{len(subset):,}")
                fc2.metric("Avg daily kWh", f"{subset['avg_daily_kWh'].mean():.2f}")
                fc3.metric("Top ACORN group", subset["Acorn_grouped"].mode().iat[0])

                # Features live on very different scales (variance is in the
                # tens, ratios are 0-1), so the bar length is normalized
                # against the full dataset's min/max — a stable 0-1 scale
                # that stays comparable across every group you pick — while
                # the label still shows the real, un-normalized value.
                raw_means = subset[FEATURE_COLS].mean()
                global_min = df_all[FEATURE_COLS].min()
                global_max = df_all[FEATURE_COLS].max()
                norm_means = (raw_means - global_min) / (global_max - global_min).replace(0, 1)
                feat_means = pd.DataFrame({
                    "Feature": [FEATURE_LABELS[f] for f in FEATURE_COLS],
                    "Normalized": norm_means[FEATURE_COLS].values,
                    "Raw": raw_means[FEATURE_COLS].round(2).values,
                })
                bar_color = ARCHETYPE_COLORS.get(focus, MUTED)
                fig_feat = px.bar(
                    feat_means, x="Normalized", y="Feature", orientation="h",
                    color_discrete_sequence=[bar_color],
                    text="Raw", range_x=[0, 1],
                )
                fig_feat.update_traces(textposition="outside")
                fig_feat.update_layout(showlegend=False, yaxis_title="", xaxis_title="")
                fig_feat.update_xaxes(showticklabels=False)
                fig_feat = px_theme(fig_feat, height=230)
                st.plotly_chart(fig_feat, use_container_width=True, config=PLOTLY_CONFIG)
                st.caption("Bar length shows share of dataset range. Label shows the actual value.")

    st.markdown(
        "<div class='highlight-box'>Sidebar filters apply to every tab.</div>",
        unsafe_allow_html=True,
    )

# ==================================================================
# TAB 2 — USAGE PATTERNS
# ==================================================================
if page == "Usage Patterns":
    st.caption("Raw consumption patterns before clustering.")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("Distribution of Average Daily Consumption")
            fig_hist = px.histogram(
                filtered, x="avg_daily_kWh", nbins=40,
                color_discrete_sequence=[SKY],
            )
            fig_hist.update_layout(bargap=0.06, showlegend=False,
                                     xaxis_title="Avg daily kWh", yaxis_title="Households")
            fig_hist = px_theme(fig_hist, height=300)
            st.plotly_chart(fig_hist, use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        with st.container(border=True):
            panel_header("Relationship Between Peak Hour and Off Peak Usage")
            fig_scatter_raw = px.scatter(
                filtered, x="offpeak_usage", y="peak_hour_usage",
                color_discrete_sequence=[MUTED],
                hover_data=["LCLid", "Acorn_grouped", "avg_daily_kWh"],
                labels={"offpeak_usage": "Off-peak usage", "peak_hour_usage": "Peak-hour usage"},
                opacity=0.55,
            )
            fig_scatter_raw = px_theme(fig_scatter_raw, height=300)
            st.plotly_chart(fig_scatter_raw, use_container_width=True, config=PLOTLY_CONFIG)

    with st.container(border=True):
        panel_header("Summary Statistics of Usage Features")
        summary = filtered[FEATURE_COLS + ["avg_daily_kWh"]].describe().T
        summary.index = [FEATURE_LABELS[i] for i in summary.index]
        st.dataframe(
            summary[["mean", "50%", "min", "max", "std"]].rename(columns={"50%": "median"}).round(3),
            use_container_width=True,
        )

# ==================================================================
# TAB 3 — CLUSTERS
# ==================================================================
if page == "Cluster Profiles":
    st.caption("A comparison of the two household archetypes.")

    p1, p2 = st.columns(2)
    p1.metric(f"{STEADY}", f"{(filtered['archetype']==STEADY).sum()} households",
               f"{(filtered['archetype']==STEADY).sum()/len(filtered)*100:.1f}% of shown")
    p2.metric(f"{MORNING}", f"{(filtered['archetype']==MORNING).sum()} households",
               f"{(filtered['archetype']==MORNING).sum()/len(filtered)*100:.1f}% of shown")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        with st.container(border=True):
            panel_header("Household Positioning by Peak and Off Peak Usage")
            fig1 = px.scatter(
                filtered, x="offpeak_usage", y="peak_hour_usage",
                color="archetype", color_discrete_map=ARCHETYPE_COLORS,
                size="daily_load_variance", size_max=28,
                hover_data=["LCLid", "Acorn_grouped", "avg_daily_kWh"],
                labels={"offpeak_usage": "Off-peak usage", "peak_hour_usage": "Peak-hour usage",
                        "archetype": ""},
            )
            fig1 = px_theme(fig1, height=320)
            st.plotly_chart(fig1, use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        with st.container(border=True):
            panel_header("Average Daily Consumption by Archetype")
            avg_by_arch = filtered.groupby("archetype")["avg_daily_kWh"].mean().reindex([STEADY, MORNING]).reset_index()
            fig2 = px.bar(
                avg_by_arch, x="archetype", y="avg_daily_kWh",
                color="archetype", color_discrete_map=ARCHETYPE_COLORS,
                text_auto=".2f", labels={"avg_daily_kWh": "Avg daily kWh", "archetype": ""},
            )
            fig2.update_layout(showlegend=False)
            fig2 = px_theme(fig2, height=320)
            st.plotly_chart(fig2, use_container_width=True, config=PLOTLY_CONFIG)

    c3, c4 = st.columns(2)
    with c3:
        with st.container(border=True):
            panel_header("Distribution of Daily Consumption Within Each Archetype")
            fig_box = px.box(
                filtered, x="archetype", y="avg_daily_kWh", color="archetype",
                color_discrete_map=ARCHETYPE_COLORS, points="outliers",
                labels={"avg_daily_kWh": "Avg daily kWh", "archetype": ""},
            )
            fig_box.update_layout(showlegend=False)
            fig_box = px_theme(fig_box, height=300)
            st.plotly_chart(fig_box, use_container_width=True, config=PLOTLY_CONFIG)
    with c4:
        with st.container(border=True):
            panel_header("Comparative Feature Profile of Both Archetypes")
            means = filtered.groupby("archetype")[FEATURE_COLS].mean().reindex([STEADY, MORNING])
            norm = (means - means.min()) / (means.max() - means.min()).replace(0, 1)
            fig_radar = go.Figure()
            for arch in [STEADY, MORNING]:
                vals = norm.loc[arch, FEATURE_COLS].tolist()
                vals.append(vals[0])
                labels = [FEATURE_LABELS[f] for f in FEATURE_COLS] + [FEATURE_LABELS[FEATURE_COLS[0]]]
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals, theta=labels, fill="toself", name=arch,
                    line_color=ARCHETYPE_COLORS[arch],
                ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)),
            )
            fig_radar = px_theme(fig_radar, height=300)
            st.plotly_chart(fig_radar, use_container_width=True, config=PLOTLY_CONFIG)

    with st.container(border=True):
        panel_header("Archetype Profile Summary")
        tbl = filtered.groupby("archetype").agg(
            Households=("LCLid", "count"),
            **{FEATURE_LABELS[f]: (f, "mean") for f in FEATURE_COLS},
            **{"Avg daily kWh": ("avg_daily_kWh", "mean")},
        ).reindex([STEADY, MORNING]).round(3)
        tbl.insert(1, "% of shown", (tbl["Households"] / tbl["Households"].sum() * 100).round(1))
        st.dataframe(tbl, use_container_width=True)

        with st.expander("Explore household-level data"):
            st.dataframe(filtered, use_container_width=True, height=300)
            st.download_button(
                "⬇ Download filtered data as CSV",
                filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_household_profiles.csv",
                mime="text/csv",
            )

# ==================================================================
# TAB 4 — MODEL CHECK
# ==================================================================
if page == "Model Evaluation":
    st.caption("Comparing clustering algorithms on the same standardized features.")

    def highlight_best(row):
        if row["Algorithm"] == "KMeans":
            return ["background-color: #E8F1FC"] * len(row)
        return [""] * len(row)

    with st.container(border=True):
        panel_header("Clustering Algorithm Evaluation Metrics")
        eval_display = eval_df.copy()
        for c in ["Silhouette Score (higher better)", "Davies-Bouldin Index (lower better)",
                  "Calinski-Harabasz Index (higher better)"]:
            eval_display[c] = eval_display[c].apply(lambda v: "Not computable" if pd.isna(v) else v)
        eval_display["n_clusters"] = eval_display["n_clusters"].apply(
            lambda v: "1 cluster + noise" if pd.isna(v) else int(v)
        )
        eval_display["Note"] = eval_display["Note"].astype(str).str.replace(
            " — ", ", ", regex=False
        ).replace("nan", "")
        st.dataframe(
            eval_display.drop(columns=["n_noise_points"]).style.apply(highlight_best, axis=1),
            use_container_width=True, hide_index=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Best Silhouette", "0.628", "K-Means")
    m2.metric("K-Means ↔ AHC", "98.4%", "492 / 500 households")
    m3.metric("DBSCAN noise", "18 (3.6%)", "resembles High-Variability")

    st.markdown(
        "<div class='insight-box'>K-Means and AHC agree on the same two group split. "
        "DBSCAN does not, as the density gap between segments is too gradual for it to separate "
        "a second cluster, though its 18 flagged households do resemble the High-Variability profile.</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        panel_header("Average Consumption by Cluster Across All Three Models")
        comp_rows = []
        km = filtered.groupby("archetype")["avg_daily_kWh"].mean()
        for arch in [STEADY, MORNING]:
            if arch in km.index:
                comp_rows.append({"Model": "K-Means", "Archetype": arch, "avg_daily_kWh": km[arch]})
        ahc = filtered.groupby("ahc_archetype")["avg_daily_kWh"].mean()
        for arch in [STEADY, MORNING]:
            if arch in ahc.index:
                comp_rows.append({"Model": "AHC", "Archetype": arch, "avg_daily_kWh": ahc[arch]})
        dbscan_label_map = {0: STEADY, -1: MORNING}
        filtered_d = filtered.copy()
        filtered_d["dbscan_label"] = filtered_d["cluster_DBSCAN"].map(dbscan_label_map)
        dbs = filtered_d.groupby("dbscan_label")["avg_daily_kWh"].mean()
        for arch in [STEADY, MORNING]:
            if arch in dbs.index:
                comp_rows.append({"Model": "DBSCAN", "Archetype": arch, "avg_daily_kWh": dbs[arch]})
        comp_df = pd.DataFrame(comp_rows)

        fig_comp = px.bar(
            comp_df, x="Model", y="avg_daily_kWh", color="Archetype",
            color_discrete_map=ARCHETYPE_COLORS, barmode="group", text_auto=".2f",
            labels={"avg_daily_kWh": "Avg daily kWh"},
        )
        fig_comp = px_theme(fig_comp, height=300)
        st.plotly_chart(fig_comp, use_container_width=True, config=PLOTLY_CONFIG)
        st.caption("DBSCAN's noise points are shown alongside High-Variability for comparison only.")

# ==================================================================
# TAB 5 — SES INSIGHTS
# ==================================================================
if page == "Socioeconomic Insights":
    st.caption("Usage archetypes viewed alongside socioeconomic status.")

    with st.container(border=True):
        panel_header("Household Distribution by Archetype and Socioeconomic Status")
        ct = pd.crosstab(filtered["archetype"], filtered["Acorn_grouped"])
        ct_pct = pd.crosstab(filtered["archetype"], filtered["Acorn_grouped"], normalize="index") * 100
        ct = ct.reindex([STEADY, MORNING])
        ct_pct = ct_pct.reindex([STEADY, MORNING])
        display_tbl = ct.astype(str) + " (" + ct_pct.round(1).astype(str) + "%)"
        display_tbl["Total"] = ct.sum(axis=1)
        st.dataframe(display_tbl, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            panel_header("Socioeconomic Composition of Each Archetype")
            cross_long = ct_pct.reset_index().melt(
                id_vars="archetype", var_name="Acorn_grouped", value_name="Percent"
            )
            fig3 = px.bar(
                cross_long, x="archetype", y="Percent", color="Acorn_grouped",
                color_discrete_map=ACORN_COLORS, barmode="stack",
                labels={"archetype": "", "Percent": "% of households"},
            )
            fig3 = px_theme(fig3, height=320)
            st.plotly_chart(fig3, use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        with st.container(border=True):
            panel_header("Household Density by Archetype and Socioeconomic Group")
            affluent_morning = ct_pct.loc[MORNING, "Affluent"] if "Affluent" in ct_pct.columns and MORNING in ct_pct.index else None
            affluent_overall = (filtered["Acorn_grouped"] == "Affluent").mean() * 100
            s1, s2 = st.columns(2)
            s1.metric("Affluent share (High-Variability)", f"{affluent_morning:.1f}%" if affluent_morning is not None else "n/a")
            s2.metric("Affluent share (overall)", f"{affluent_overall:.1f}%")
            fig_heat = px.density_heatmap(
                filtered, x="archetype", y="Acorn_grouped", z="avg_daily_kWh", histfunc="count",
                color_continuous_scale=["#f7f8fa", SKY],
                labels={"archetype": "", "Acorn_grouped": "", "z": "Households"},
            )
            fig_heat = px_theme(fig_heat, height=250)
            st.plotly_chart(fig_heat, use_container_width=True, config=PLOTLY_CONFIG)

    st.markdown(
        "<div class='insight-box'>High-Variability Users skew more Affluent than the overall "
        "sample. Adversity households are under represented within this group. Steady Low "
        "Users mirror the overall mix closely.</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<div class='caution-box'>This reflects an association rather than a cause. Dwelling "
        "size, appliances, or routines could explain the link but are not measured here.</div>",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------
    # Decision-support playbook. A group is selected, and the data
    # observed for it is set out alongside two non-prescriptive angles
    # a planner might weigh. This is framed as a set of considerations
    # rather than instructions: the dashboard surfaces the pattern, and
    # the planner still makes the call.
    # ---------------------------------------------------------------
    UNCLUSTERED = "Unclustered Households (DBSCAN)"
    PLAYBOOK = {
        STEADY: {
            "observed": (
                "This group accounts for 91.6 percent of households. Consumption remains "
                "low and relatively stable throughout the day, and the group is distributed "
                "across all socioeconomic categories in proportions close to the overall sample."
            ),
            "intervention": (
                "General efficiency messaging or appliance upgrade rebates may be a "
                "reasonable fit, since consumption shows limited peak demand for time of "
                "use pricing to act on."
            ),
            "consideration": (
                "Broad applicability keeps outreach costs low, although the potential "
                "saving per household remains modest given an already low baseline of usage."
            ),
        },
        MORNING: {
            "observed": (
                "This group accounts for 8.4 percent of households. Consumption is "
                "substantially higher and far more variable from day to day than the rest "
                "of the sample (daily load variance roughly 16 times greater), rather than "
                "concentrated in any particular time of day. The group also skews toward "
                "Affluent socioeconomic categories."
            ),
            "intervention": (
                "Time of use tariffs or a demand response programme targeting high and "
                "variable consumption could be more effective for this group, given its "
                "higher peak demand relative to Steady Low Users."
            ),
            "consideration": (
                "An Affluent skew may support smoother adoption of smart home technology, "
                "though price sensitivity could be lower, so incentive design would "
                "require further testing."
            ),
        },
        UNCLUSTERED: {
            "observed": (
                "This group comprises 18 households, or 3.6 percent of the sample, that "
                "DBSCAN could not confidently assign to a cluster. Their usage pattern "
                "most closely resembles High-Variability Users."
            ),
            "intervention": (
                "A manual review is recommended before these households are included in "
                "a High-Variability programme, as K-Means and AHC did not independently "
                "confirm this grouping."
            ),
            "consideration": (
                "Given the small sample size, this group is better treated as a shortlist "
                "for further investigation than as a segment for direct action."
            ),
        },
    }
    PLAYBOOK_ACCENT = {STEADY: SKY, MORNING: DEEP, UNCLUSTERED: MUTED}
    PLAYBOOK_TINT = {STEADY: "#EAF3FD", MORNING: "#E4EAF2", UNCLUSTERED: "#F2F4F7"}

    with st.container(border=True):
        panel_header("Decision Support for Energy Planners", "Select a group to view the observed pattern and its planning implications.")
        planner_choice = st.pills(
            "Choose a group", options=list(PLAYBOOK.keys()),
            selection_mode="single", default=STEADY, key="planner_focus",
            label_visibility="collapsed",
        )
        choice = planner_choice or STEADY
        entry = PLAYBOOK[choice]
        accent = PLAYBOOK_ACCENT[choice]
        tint = PLAYBOOK_TINT[choice]
        style_attr = f"style='--accent:{accent}; --accent-tint:{tint};'"

        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            st.markdown(
                f"<div class='plan-card' {style_attr}><div class='kicker'>Observed Pattern</div>"
                f"<p>{entry['observed']}</p></div>", unsafe_allow_html=True,
            )
        with pc2:
            st.markdown(
                f"<div class='plan-card' {style_attr}><div class='kicker'>Suggested Intervention</div>"
                f"<p>{entry['intervention']}</p></div>", unsafe_allow_html=True,
            )
        with pc3:
            st.markdown(
                f"<div class='plan-card' {style_attr}><div class='kicker'>Planning Consideration</div>"
                f"<p>{entry['consideration']}</p></div>", unsafe_allow_html=True,
            )
        st.caption("Based on patterns observed in the current data. Intended as a starting point for discussion rather than a directive.")
