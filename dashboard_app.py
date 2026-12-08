#!/usr/bin/env python3
"""
Bangkok CCTV Image Analysis — Interactive Analytical Dashboard (Components 3 & 4)
Course: 2190513 Data Science (ICE), Semester 2026/1

Run:
    python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv
    streamlit run dashboard_app.py

Every number on this page is read from the pipeline outputs. Nothing is hard-coded, so the
insights always describe the data that was actually processed.

Page layout (one question per tab):
    Overview            what did we find?
    Map & cameras       where is it busy, and what does one camera look like?
    Time & weather      when is it busy, and does rain or PM2.5 matter?
    Camera types        which cameras behave alike, and which frames are unusual?
    Forecast            how predictable is congestion? (with a what-if tool)
    Data & method       how clean is the data, what are the limits, where was Gen AI used?
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

try:
    import joblib

    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

# ---------------------------------------------------------------------------
# EDIT THIS so it is true for your group (course FAQ: say where and why Gen AI was used).
# ---------------------------------------------------------------------------
GENAI_DISCLOSURE = [
    {
        "Where": "First draft of pipeline, dashboard and notebook",
        "Tool": "Gemini",
        "Why / how": "Generated the initial module structure (scrapers, OpenCV checks, Streamlit layout).",
    },
    {
        "Where": "Code review and corrections",
        "Tool": "Claude",
        "Why / how": "Found and fixed: Wikipedia scraper that never parsed, invented camera coordinates, silent synthetic "
        "fallbacks, rain test confounded by time of day, target leakage in lag features. Rewrote the real-image path.",
    },
    {
        "Where": "Running on the BMA images, checking outputs, interpretation, slides and video",
        "Tool": "Group members",
        "Why / how": "REPLACE with what the group actually did: e.g. ran the full pipeline, manually counted the "
        "validation frames, chose thresholds, interpreted results, recorded the video.",
    },
]

st.set_page_config(page_title="Bangkok CCTV Traffic Intelligence", page_icon="🚦", layout="wide", initial_sidebar_state="expanded")

DATA_DIR = Path("data")
MASTER_PATH = DATA_DIR / "processed" / "master_traffic_dataset.csv"
MASTER_PARQUET = DATA_DIR / "processed" / "master_traffic_dataset.parquet"
CLUSTERS_PATH = DATA_DIR / "processed" / "camera_clusters.csv"
AUDIT_PATH = DATA_DIR / "processed" / "data_quality_audit.csv"
ANOMALIES_PATH = DATA_DIR / "processed" / "traffic_anomalies.csv"
SUMMARY_PATH = DATA_DIR / "models" / "analysis_summary.json"
MODEL_PATH = DATA_DIR / "models" / "congestion_model.joblib"
SAMPLES_DIR = DATA_DIR / "processed" / "validation_samples"
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# ---------------------------------------------------------------------------
# Colours. One job per colour so the same thing looks the same on every tab.
# The cluster set was checked for colour-blind separation (all pairs).
# ---------------------------------------------------------------------------
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9aa3ad"
INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e9ed"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # low -> high
CLUSTER_COLOURS = ["#257de0", "#f2a600", "#008a17", "#ee7fac", "#6a4ce2", "#ec4647"]
WEATHER_COLOURS = {"Dry": ORANGE, "Rain": BLUE}
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"

CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
h1 {font-size: 1.9rem !important; letter-spacing: -0.01em; margin-bottom: 0.1rem !important;}
h3 {font-size: 1.12rem !important; margin-top: 0.4rem !important;}
[data-testid="stMetric"] {background: #ffffff; border: 1px solid #e6e9ed; border-radius: 12px; padding: 14px 16px;}
[data-testid="stMetricLabel"] p {font-size: 0.82rem; color: #666666;}
[data-testid="stMetricValue"] {font-size: 1.55rem; font-weight: 650;}
button[data-baseweb="tab"] {padding: 0 14px !important; height: 44px;}
button[data-baseweb="tab"] p, button[data-baseweb="tab"] div {font-size: 1.0rem !important; font-weight: 600;}
div[data-baseweb="tab-list"] {gap: 4px;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 0.35rem 0 1.0rem 0;}
.chip {background: #f1f4f8; border: 1px solid #e1e6ec; border-radius: 999px; padding: 3px 12px; font-size: 0.82rem; color: #3d4650;}
.chip b {color: #191919; font-weight: 650;}
.chip.ok {background: #eaf7ec; border-color: #c9e9ce;}
.chip.warn {background: #fff4dc; border-color: #f3dfae;}
.finding-title {font-weight: 650; font-size: 1.0rem; margin-bottom: 0.25rem; color: #191919;}
.finding-num {display: inline-block; min-width: 1.5rem; height: 1.5rem; line-height: 1.5rem; text-align: center; border-radius: 999px;
              background: #257de0; color: #ffffff; font-size: 0.8rem; font-weight: 650; margin-right: 0.5rem;}
.lead {color: #3d4650; font-size: 0.98rem; margin: -0.2rem 0 0.9rem 0;}
</style>
"""


def _stretch_kwargs() -> dict:
    """Streamlit renamed use_container_width to width='stretch'; support both."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 52) else {"use_container_width": True}


STRETCH = _stretch_kwargs()


# --------------------------------------------------------------------------- data loading
@st.cache_data(show_spinner="Loading pipeline outputs…")
def load_datasets():
    ids = {"camera_id": str}
    master = None
    if MASTER_PARQUET.exists():  # about 15x smaller than the CSV, so the page opens faster
        try:
            master = pd.read_parquet(MASTER_PARQUET)
            master["camera_id"] = master["camera_id"].astype(str)
            for col in ("timestamp", "timestamp_hour"):
                master[col] = pd.to_datetime(master[col])
        except Exception:
            master = None
    if master is None:
        master = pd.read_csv(MASTER_PATH, parse_dates=["timestamp", "timestamp_hour"], dtype=ids, low_memory=False)
    clusters = pd.read_csv(CLUSTERS_PATH, dtype=ids)
    audit = pd.read_csv(AUDIT_PATH, dtype=ids)
    anomalies = pd.read_csv(ANOMALIES_PATH, parse_dates=["timestamp"], dtype=ids, low_memory=False)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return master, clusters, audit, anomalies, summary


@st.cache_resource
def load_model():
    if HAS_JOBLIB and MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def fmt_p(p) -> str:
    if p is None:
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


# --------------------------------------------------------------------------- chart helpers
def style(fig, height: int = 340, legend_top: bool = True):
    """Same look for every chart: quiet grid, readable text, legend above the plot."""
    fig.update_layout(
        height=height, font={"family": FONT, "size": 13, "color": INK}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 58, "r": 24, "t": 40 if legend_top else 14, "b": 52}, hoverlabel={"font": {"family": FONT, "size": 13}},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0, "title": {"text": ""}}, bargap=0.25,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": INK_SOFT}, title_font={"color": INK_SOFT, "size": 12}, title_standoff=10)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont={"color": INK_SOFT}, title_font={"color": INK_SOFT, "size": 12}, title_standoff=10, ticksuffix=" ")
    return fig


def show(fig, key: str, **kwargs):
    return st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, **STRETCH, **kwargs)


def label_margin(labels, px_per_char: float = 7.2, lo: int = 80, hi: int = 300) -> int:
    """Left margin wide enough for the longest category label."""
    longest = max((len(str(v)) for v in labels), default=0)
    return int(min(max(longest * px_per_char + 16, lo), hi))


def hbar(df: pd.DataFrame, x: str, y: str, x_title: str, height: int = 360, hover: dict | None = None):
    """Ranked horizontal bars in one colour, each bar labelled with its value."""
    fig = px.bar(df, x=x, y=y, orientation="h", text=x, hover_data=hover, labels={x: x_title, y: ""})
    fig.update_traces(marker_color=BLUE, texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    style(fig, height, legend_top=False)
    fig.update_xaxes(showgrid=True, gridcolor=GRID, range=[0, float(df[x].max()) * 1.15 if len(df) else 1])
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin={"l": label_margin(df[y])})
    return fig


def scatter_map(df: pd.DataFrame, **kwargs):
    """Uses the MapLibre-based px.scatter_map when available (Plotly >= 5.24), else the older mapbox trace."""
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(df, **kwargs)
        fig.update_layout(map_style="carto-positron")
    else:
        fig = px.scatter_mapbox(df, **kwargs)
        fig.update_layout(mapbox_style="carto-positron")
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0}, font={"family": FONT, "size": 13},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 0.01, "x": 0.01, "bgcolor": "rgba(255,255,255,0.88)", "title": {"text": ""}},
                      coloraxis_colorbar={"title": {"text": "Congestion<br>Index", "font": {"size": 12}}, "thickness": 12, "len": 0.6})
    return fig


def metric(col, label, value, note=None, help=None):
    """A KPI card. The note is plain grey text, with no up/down arrow (it is context, not a change)."""
    kwargs = {"delta_color": "off", "help": help}
    try:
        col.metric(label, value, note, delta_arrow="off", **kwargs)
    except TypeError:  # older Streamlit
        col.metric(label, value, note, **kwargs)


def choice(container, label, options, key, help=None):
    """Compact one-line option buttons (falls back to radio buttons on older Streamlit)."""
    if hasattr(container, "segmented_control"):
        st.session_state.setdefault(key, options[0])
        value = container.segmented_control(label, options, key=key, help=help)
        return value or options[0]
    return container.radio(label, options, horizontal=True, key=key, help=help)


def chips(items: list[tuple[str, str, str]]):
    """Small status pills under the title: (label, value, css class)."""
    html = "".join(f'<span class="chip {cls}">{label} <b>{value}</b></span>' for label, value, cls in items)
    st.markdown(f'<div class="chips">{html}</div>', unsafe_allow_html=True)


def lead(text: str):
    st.markdown(f'<p class="lead">{text}</p>', unsafe_allow_html=True)


def split_insight(text: str) -> tuple[str, str]:
    m = re.match(r"\*\*(.+?)\.\*\*\s*(.*)", text, re.S)
    return (m.group(1), m.group(2)) if m else ("Finding", text)


def build_insights(summary: dict, master: pd.DataFrame) -> list[str]:
    """Writes the Component 4 insights from the computed results (wording changes with the evidence)."""
    hyp, out = summary["hypothesis_tests"], []
    strict = hyp["bonferroni_alpha_4_tests"]

    wk = master[master["is_weekend"] == 0].groupby("hour")["congestion_index"].mean()
    we = master[master["is_weekend"] == 1].groupby("hour")["congestion_index"].mean()
    if len(wk):
        am, pm = wk[wk.index < 12], wk[wk.index >= 12]
        text = "**Daily rhythm.** On weekdays congestion peaks around "
        text += f"**{int(am.idxmax()):02d}:00** (index {am.max():.0f}) and **{int(pm.idxmax()):02d}:00** (index {pm.max():.0f})."
        if len(we) and int(am.idxmax()) in we.index:
            text += f" At the weekday morning peak hour, weekends are {wk[am.idxmax()] - we[am.idxmax()]:.0f} index points lower."
        out.append(text)

    rc = hyp["rain_congestion"]
    if rc["status"] == "ok":
        adj, (lo, hi) = rc["adjusted"], rc["adjusted"]["ci95"]
        lead = (
            f"**Rain and congestion.** Comparing rainy and dry rows directly gives {rc['naive']['lift_pct']:+.0f}%, but rain "
            "clusters in particular hours, so that figure mixes rain with time of day. After removing each camera's usual level for the hour, "
        )
        detail = f"(95% CI {lo:+.1f} to {hi:+.1f}, p {fmt_p(adj['p_value'])}; {rc['n_rain_hours']} rainy vs {rc['n_dry_hours']} dry hours)"
        if adj["p_value"] < strict:
            out.append(lead + f"rainy hours are **{abs(adj['diff']):.1f} index points {'higher' if adj['diff'] > 0 else 'lower'}** than dry hours {detail}.")
        else:
            out.append(lead + f"the difference of {adj['diff']:+.1f} index points is **not statistically significant** {detail}.")
    else:
        out.append(f"**Rain and congestion.** Only {rc['n_rain_hours']} rainy hours fall inside the image period, too few to test a rain effect.")

    rm = hyp["rain_motorcycle_share"]
    if rm["status"] == "ok":
        adj = rm["adjusted"]
        if adj["p_value"] < strict:
            out.append(
                f"**Rain and motorcycles.** The motorcycle share of detected vehicles changes by **{adj['diff']:+.1f} percentage points** "
                f"in rainy hours (p {fmt_p(adj['p_value'])}). Caveat: this is the share *detected*; rain also makes small vehicles harder to detect, "
                "so part of the drop can be a camera effect rather than riders switching mode."
            )
        else:
            out.append(f"**Rain and motorcycles.** No significant change in motorcycle share in rainy hours (p {fmt_p(adj['p_value'])}).")

    lag = hyp["traffic_pm25_lag"]
    if lag["status"] == "ok":
        r_d, p_d = lag.get("r_deseason_at_best_lag"), lag.get("p_deseason_at_best_lag")
        if lag["best_p_raw"] >= strict or lag["best_r_raw"] <= 0:
            out.append(f"**Traffic and PM2.5.** No clear relationship between city-wide traffic volume and PM2.5 at any lag from -3 to +6 h "
                       f"(strongest: r = {lag['best_r_raw']:.2f} at {lag['best_lag_h']:+d} h).")
        else:
            holds = r_d is not None and p_d is not None and p_d < strict and r_d > 0
            text = (
                f"**Traffic and PM2.5.** City-wide traffic volume correlates most with PM2.5 **{lag['best_lag_h']} h later** (r = {lag['best_r_raw']:.2f}). "
                f"Once the shared daily cycle is removed from both series the correlation is r = {r_d:.2f} (p {fmt_p(p_d)}): "
            )
            text += (
                "hours with more traffic than usual are followed by more PM2.5 than usual, which supports using CCTV counts as an early signal."
                if holds
                else "the link is explained by both following the same daily pattern, so this data does not show traffic *driving* PM2.5 hour to hour."
            )
            out.append(text)

    lc = hyp["lighting_confidence"]
    if lc["status"] == "ok":
        stats_txt = f"{lc['day_mean']:.2f} by day vs {lc['night_mean']:.2f} at night (paired over {lc['n_cameras']} cameras, p {fmt_p(lc['p_value'])})"
        if lc["p_value"] < strict and lc["diff"] > 0:
            out.append(f"**Night-time measurement bias.** Mean YOLO confidence is lower at night: {stats_txt}. Night counts are therefore more "
                       "likely to be undercounts, and low night congestion should be read with that in mind.")
        else:
            out.append(f"**Detection confidence by lighting.** No significant day/night difference in mean YOLO confidence: {stats_txt}.")

    cl = summary["clustering"]
    sizes = ", ".join(f"{name} ({n})" for name, n in cl["cluster_sizes"].items())
    out.append(f"**Camera types.** K-Means on traffic behaviour separates {cl['chosen_k']} groups: {sizes}. "
               f"Silhouette {cl['silhouette_by_k'].get('k=' + str(cl['chosen_k']), float('nan')):.2f}: the groups overlap, so treat them as tendencies, not hard classes.")

    fc = summary["forecasting"]
    if fc.get("status") == "ok":
        best, base = fc["models"][fc["best_model"]], fc["baselines"][fc["best_baseline"]]
        gain = fc["mae_improvement_vs_best_baseline_pct"]
        text = (f"**Predictability.** The best model ({fc['best_model'].replace('_', ' ')}) reaches MAE {best['MAE']:.1f} index points on the last "
                f"20% of the period, against {base['MAE']:.1f} for the best simple baseline ({fc['best_baseline'].replace('_', ' ')}): {gain:+.1f}%.")
        text += (" Most of what can be predicted is already in each camera's usual hourly profile." if gain < 5 else
                 " Recent frames and weather add real information beyond the usual hourly profile.")
        out.append(text)
    return out


# --------------------------------------------------------------------------- sidebar
FILTER_KEYS = ("f_day", "f_weather", "f_hours", "f_clusters", "f_districts")


def _reset_filters():
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def sidebar_filters(master: pd.DataFrame, summary: dict) -> pd.DataFrame:
    sb = st.sidebar
    sb.markdown("### Filters")
    sb.caption("Filters change the charts. The tested results (rain, PM2.5, forecast) always use the full period.")

    day = choice(sb, "Days", ["All", "Weekdays", "Weekends"], "f_day")
    weather = choice(sb, "Weather", ["All", "Dry", "Rain"], "f_weather", help="Rain = more than 0.5 mm in that hour (one city-wide weather series).")
    h_min, h_max = int(master["hour"].min()), int(master["hour"].max())
    hours = sb.slider("Hour of day", h_min, h_max, (h_min, h_max), key="f_hours", format="%d:00",
                      help=f"The images cover {h_min:02d}:00 to {h_max:02d}:59 each day.")
    all_clusters = sorted(master["cluster_name"].dropna().unique().tolist())
    sel_clusters = sb.multiselect("Camera type", all_clusters, key="f_clusters", placeholder="All camera types",
                                  help="Groups found by K-Means from each camera's traffic behaviour.")
    all_districts = sorted(master["district"].dropna().unique().tolist())
    sel_districts = sb.multiselect("District", all_districts, key="f_districts", placeholder="All districts",
                                   help="Nearest district centre (approximate).")

    df = master[master["hour"].between(hours[0], hours[1])]
    if sel_clusters:
        df = df[df["cluster_name"].isin(sel_clusters)]
    if sel_districts:
        df = df[df["district"].isin(sel_districts)]
    if weather != "All":
        df = df[df["is_raining"] == (1 if weather == "Rain" else 0)]
    if day != "All":
        df = df[df["is_weekend"] == (1 if day == "Weekends" else 0)]

    share = len(df) / max(len(master), 1)
    sb.progress(min(share, 1.0), text=f"**{len(df):,}** of {len(master):,} frames · **{df['camera_id'].nunique()}** cameras")
    sb.button("Reset filters", on_click=_reset_filters, **STRETCH)

    with sb.expander("About this data"):
        period, prov = summary["period"], summary.get("external_data_provenance", {})
        st.markdown(f"**Period** {period['start'][:10]} to {period['end'][:10]}  \n**Mode** {summary['mode']}  \n"
                    f"**Built** {str(summary.get('generated_at', ''))[:16].replace('T', ' ')}")
        if prov:
            st.markdown("**Extra sources**  \n" + "  \n".join(f"{k.replace('_', ' ')}: {v}" for k, v in prov.items()))
    return df.copy()


# --------------------------------------------------------------------------- tabs
def tab_overview(df, master, summary):
    hyp, fc = summary["hypothesis_tests"], summary["forecasting"]
    rc = hyp["rain_congestion"]

    k1, k2, k3, k4, k5 = st.columns(5)
    metric(k1, "Images checked", f"{summary['total_raw_images_audited']:,}", f"{summary['retained_rate_pct']}% kept",
           "Every image was checked for darkness, blur, glare and frozen feeds before counting vehicles.")
    metric(k2, "Congestion Index", f"{df['congestion_index'].mean():.1f} / 100", "current selection",
           "Mean over the frames selected in the sidebar. 100 = as busy as that camera normally gets (its 95th percentile).")
    if rc["status"] == "ok":
        sig = rc["adjusted"]["p_value"] < hyp["bonferroni_alpha_4_tests"]
        metric(k3, "Rain effect", f"{rc['adjusted']['diff']:+.1f} pts", f"p {fmt_p(rc['adjusted']['p_value'])} · {'significant' if sig else 'not significant'}",
               "Rainy vs dry hours after removing each camera's usual level for the hour. Full period.")
    else:
        metric(k3, "Rain effect", "n/a", f"{rc['n_rain_hours']} rainy hours")
    metric(k4, "Motorcycle share", f"{100 * df['motorcycle_share'].mean():.1f}%", "current selection",
           "Share of detected vehicles. Small vehicles are harder to detect, so this is likely an undercount.")
    if fc.get("status") == "ok":
        metric(k5, "Forecast error (MAE)", f"{fc['models'][fc['best_model']]['MAE']:.1f} pts", f"{fc['mae_improvement_vs_best_baseline_pct']:+.1f}% vs baseline",
               "Mean absolute error of the best model on the last 20% of the period, compared with the best simple baseline.")
    else:
        metric(k5, "Forecast error (MAE)", "n/a")

    st.markdown("### Key findings")
    lead("Written from the computed results. The wording follows the evidence: an effect is only stated when the test supports it.")
    insights = [split_insight(t) for t in build_insights(summary, master)]
    cols = st.columns(2)
    for i, (title, body) in enumerate(insights):
        with cols[i % 2].container(border=True):
            st.markdown(f'<div class="finding-title"><span class="finding-num">{i + 1}</span>{title}</div>', unsafe_allow_html=True)
            st.markdown(body)

    st.markdown("### A typical day")
    c1, c2 = st.columns([3, 2])
    with c1:
        prof = df.groupby(["hour", "is_weekend"], as_index=False)["congestion_index"].mean()
        prof["Day type"] = prof["is_weekend"].map({0: "Weekdays", 1: "Weekends"})
        fig = px.line(prof, x="hour", y="congestion_index", color="Day type", markers=True,
                      color_discrete_map={"Weekdays": BLUE, "Weekends": ORANGE}, labels={"hour": "Hour of day", "congestion_index": "Mean Congestion Index"})
        fig.update_traces(line={"width": 2.5}, marker={"size": 7}, hovertemplate="%{x}:00<br>Index %{y:.1f}<extra>%{fullData.name}</extra>")
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(rangemode="tozero")
        show(style(fig, 330), "ov_day")
    with c2:
        with st.container(border=True):
            st.markdown("**How to read the Congestion Index**")
            st.markdown(
                "- Each frame's vehicles are converted to passenger-car units (a bus counts more than a motorcycle).\n"
                "- That volume is divided by the camera's own busy level (95th percentile) and scaled to 0–100.\n"
                "- So **50 means half as full as that camera usually gets**. It compares a road with itself, not with other roads.\n"
                "- It measures how full the view is, not speed. Night values are likely too low because detection is weaker in the dark."
            )


def tab_map(df, master, anomalies):
    cam_agg = df.groupby(["camera_id", "location_name", "district", "cluster_name", "lat", "lon"], as_index=False, dropna=False).agg(
        avg_congestion=("congestion_index", "mean"), avg_pce=("pce_volume", "mean"), moto_share=("motorcycle_share", "mean"), frames=("congestion_index", "size"))
    cam_map = cam_agg.dropna(subset=["lat", "lon"]).copy()
    cam_map["marker_size"] = cam_map["avg_pce"].fillna(0).clip(lower=0.5)

    top_l, top_r = st.columns([3, 2])
    top_l.markdown(f"### {len(cam_map)} cameras on the map")
    color_by = top_r.radio("Colour by", ["Congestion Index", "Camera type"], horizontal=True, key="map_colour", label_visibility="collapsed")
    common = dict(lat="lat", lon="lon", size="marker_size", size_max=16, hover_name="location_name", custom_data=["camera_id"], zoom=10.6, height=500,
                  hover_data={"camera_id": True, "district": True, "cluster_name": True, "avg_congestion": ":.1f", "avg_pce": ":.1f", "moto_share": ":.1%",
                              "frames": ":,", "marker_size": False, "lat": False, "lon": False},
                  labels={"avg_congestion": "Congestion Index", "avg_pce": "Volume (PCE)", "moto_share": "Motorcycle share", "cluster_name": "Camera type",
                          "camera_id": "Camera", "district": "District", "frames": "Frames"},
                  center={"lat": float(cam_map["lat"].mean()), "lon": float(cam_map["lon"].mean())})
    if color_by == "Congestion Index":
        fig_map = scatter_map(cam_map, color="avg_congestion", color_continuous_scale=SEQ_BLUES[1:], **common)
    else:
        names = sorted(master["cluster_name"].dropna().unique().tolist())  # fixed order: a type keeps its colour under any filter
        cmap = {n: CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)] for i, n in enumerate(names)}
        fig_map = scatter_map(cam_map, color="cluster_name", color_discrete_map=cmap, category_orders={"cluster_name": names}, **common)
    event = None
    try:
        event = st.plotly_chart(fig_map, key="map", theme=None, on_select="rerun", selection_mode="points",
                                config={"displayModeBar": False, "scrollZoom": True}, **STRETCH)
    except TypeError:  # older Streamlit without chart selection
        st.plotly_chart(fig_map, key="map_static", theme=None, config={"displayModeBar": False, "scrollZoom": True}, **STRETCH)
    st.caption("Bigger marker = more traffic volume in frame. Darker blue = closer to that camera's own busy level. "
               "Click a marker to open that camera below.")

    # A click on the map chooses the camera in the picker below.
    picked = None
    try:
        points = event["selection"]["points"] if event else []
        if points:
            picked = str(points[0]["customdata"][0])
    except (KeyError, IndexError, TypeError):
        picked = None
    options = cam_agg.sort_values("location_name")["camera_id"].tolist()
    if picked and picked in options and st.session_state.get("_last_map_pick") != picked:
        st.session_state["_last_map_pick"] = picked
        st.session_state["cam_pick"] = picked
    if st.session_state.get("cam_pick") not in options:
        st.session_state.pop("cam_pick", None)

    st.markdown("### Look at one camera")
    labels = cam_agg.set_index("camera_id")["location_name"].astype(str).to_dict()
    cam = st.selectbox("Camera", options, key="cam_pick", format_func=lambda c: f"{labels.get(c, '')}  ·  {c}",
                       help="Type to search by place name or camera number.")
    info = cam_agg[cam_agg["camera_id"] == cam].iloc[0]
    cam_all = master[master["camera_id"] == cam].sort_values("timestamp")
    cam_anom = anomalies[anomalies["camera_id"] == cam]
    transit = cam_all["nearest_transit_km"].dropna()
    chips([("Mean Congestion Index", f"{info['avg_congestion']:.1f}", ""), ("Type", str(info["cluster_name"]), ""), ("District", str(info["district"]), ""),
           ("Nearest rail station", f"{transit.iloc[0]:.2f} km" if len(transit) else "n/a", ""),
           ("Frames", f"{len(cam_all):,}", ""), ("Flagged as unusual", f"{len(cam_anom)}", "")])

    left, right = st.columns([3, 1])
    with left:
        # Hourly means on a complete hourly grid, so the hours without images (night) show as gaps instead of straight lines.
        hourly = cam_all.groupby("timestamp_hour")[["congestion_index", "expected_congestion"]].mean()
        if len(hourly):
            hourly = hourly.reindex(pd.date_range(hourly.index.min(), hourly.index.max(), freq="h"))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hourly.index, y=hourly["expected_congestion"], mode="lines", name="Usual for the hour", connectgaps=False,
                                 line={"color": GREY, "width": 2, "dash": "dot"}, hovertemplate="Usual %{y:.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=hourly.index, y=hourly["congestion_index"], mode="lines", name="Observed (hourly mean)", connectgaps=False,
                                 line={"color": BLUE, "width": 2}, hovertemplate="%{x|%a %d %b %H:00}<br>Observed %{y:.0f}<extra></extra>"))
        if not cam_anom.empty:
            fig.add_trace(go.Scatter(x=cam_anom["timestamp"], y=cam_anom["congestion_index"], mode="markers", name="Frame flagged as unusual",
                                     marker={"color": CRITICAL, "size": 9, "symbol": "x"}, hovertemplate="%{x|%a %d %b %H:%M}<br>Flagged frame, index %{y:.0f}<extra></extra>"))
        fig.update_yaxes(title_text="Congestion Index", range=[0, 105])
        fig.update_xaxes(tickformat="%a %d", dtick=24 * 3600 * 1000)
        show(style(fig, 330), "cam_timeline")
    with right:
        sample = sorted(SAMPLES_DIR.glob(f"{cam}__*.jpg")) if SAMPLES_DIR.exists() else []
        if sample:
            st.image(str(sample[0]), caption="Sample frame with YOLO detections", **STRETCH)
        else:
            st.info("No sample frame saved for this camera.")

    st.markdown("### Rankings")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Cameras most often near their own busy level**")
        top = cam_agg.sort_values("avg_congestion", ascending=False).head(10).copy()
        top["label"] = top["location_name"].astype(str).str.slice(0, 32) + " · " + top["camera_id"]
        show(hbar(top, "avg_congestion", "label", "Mean Congestion Index", hover={"district": True, "frames": True}), "top_cams")
    with c2:
        st.markdown("**Districts by mean Congestion Index**")
        dist = df.groupby("district", as_index=False).agg(congestion_index=("congestion_index", "mean"), cameras=("camera_id", "nunique"))
        dist = dist.sort_values("congestion_index", ascending=False).head(10)
        show(hbar(dist, "congestion_index", "district", "Mean Congestion Index", hover={"cameras": True}), "top_dist")
    st.caption("District = nearest district centre scraped from Wikipedia (approximate, no boundary polygons). "
               "A district with one or two cameras reflects those cameras, not the whole district.")
    out = cam_agg.drop(columns=["lat", "lon"]).rename(columns={"avg_congestion": "mean_congestion_index", "avg_pce": "mean_pce_volume",
                                                               "moto_share": "motorcycle_share"}).round(3)
    st.download_button("Download camera summary (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "camera_summary.csv", "text/csv")


def tab_time_weather(df, summary):
    hyp = summary["hypothesis_tests"]
    rc = hyp["rain_congestion"]

    st.markdown("### When is it busy?")
    piv = df.pivot_table(index="day_name", columns="hour", values="congestion_index", aggfunc="mean")
    piv = piv.reindex([d for d in DAY_ORDER if d in piv.index])
    fig_heat = px.imshow(piv, color_continuous_scale=SEQ_BLUES, aspect="auto", text_auto=".0f", labels={"x": "Hour of day", "y": "", "color": "Index"})
    fig_heat.update_traces(xgap=2, ygap=2, hovertemplate="%{y} %{x}:00<br>Index %{z:.1f}<extra></extra>")
    fig_heat.update_xaxes(dtick=1, side="bottom")
    style(fig_heat, 80 + 42 * max(len(piv), 1), legend_top=False)
    fig_heat.update_layout(coloraxis_colorbar={"thickness": 12, "len": 0.9, "title": {"text": "Index", "font": {"size": 12}}}, margin={"l": 96})
    fig_heat.update_yaxes(showgrid=False)
    show(fig_heat, "heat")
    st.caption("Mean Congestion Index for each day and hour. Darker = busier. The period is one week, so each cell is one day.")

    st.markdown("### Does rain change congestion?")
    c1, c2 = st.columns(2)
    with c1:
        by_hour = df.groupby(["hour", "is_raining"], as_index=False).agg(congestion=("congestion_index", "mean"), frames=("congestion_index", "size"))
        by_hour["Weather"] = by_hour["is_raining"].map({0: "Dry", 1: "Rain"})
        fig_rain = px.line(by_hour, x="hour", y="congestion", color="Weather", markers=True, hover_data={"frames": ":,"}, color_discrete_map=WEATHER_COLOURS,
                           labels={"hour": "Hour of day", "congestion": "Mean Congestion Index", "frames": "Frames"})
        fig_rain.update_traces(line={"width": 2.5}, marker={"size": 7})
        fig_rain.update_xaxes(dtick=1)
        fig_rain.update_yaxes(rangemode="tozero")
        show(style(fig_rain, 330), "rain_hour")
        st.caption("Compare the two lines at the same hour. A plain rainy-vs-dry average would also pick up which hours it tends to rain, "
                   "so the test below removes each camera's usual level for the hour first.")
    with c2:
        modal = df.groupby("is_raining", as_index=False)[["car", "motorcycle", "bus", "truck"]].mean()
        modal["Weather"] = modal["is_raining"].map({0: "Dry", 1: "Rain"})
        modal_m = modal.melt(id_vars="Weather", value_vars=["car", "motorcycle", "bus", "truck"], var_name="Vehicle", value_name="Mean count per frame")
        fig_mix = px.bar(modal_m, x="Vehicle", y="Mean count per frame", color="Weather", barmode="group", color_discrete_map=WEATHER_COLOURS, text_auto=".2f")
        fig_mix.update_traces(textposition="outside", cliponaxis=False)
        fig_mix.update_xaxes(title_text="")
        show(style(fig_mix, 330), "mix")
        st.caption("Vehicles detected per frame, by type. A lower motorcycle count in rain can also be a camera effect: small vehicles are harder to detect on a wet image.")

    rows = []
    for label, key, unit in (("Congestion Index", "rain_congestion", "index points"), ("Motorcycle share", "rain_motorcycle_share", "percentage points")):
        h = hyp[key]
        if h["status"] == "ok":
            a = h["adjusted"]
            verdict = "Significant" if a["p_value"] < hyp["bonferroni_alpha_4_tests"] else "Not significant"
            rows.append({"Outcome": label, "Simple difference": f"{h['naive']['lift_pct']:+.1f}%", "Hour-adjusted difference": f"{a['diff']:+.2f} {unit}",
                         "95% CI": f"{a['ci95'][0]:+.2f} to {a['ci95'][1]:+.2f}", "p-value": fmt_p(a["p_value"]), "Result": verdict})
        else:
            rows.append({"Outcome": label, "Simple difference": f"{h['naive']['lift_pct']:+.1f}%", "Hour-adjusted difference": "not tested",
                         "95% CI": "", "p-value": "", "Result": "Too few rainy hours"})
    st.markdown("**Tested effect of rain (full period)**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, **STRETCH)
    st.caption(f"Welch's t-test on hourly means of residuals ({rc['n_rain_hours']} rainy hours, {rc['n_dry_hours']} dry hours). "
               f"Four tests are reported, so p is judged against {hyp['bonferroni_alpha_4_tests']} (Bonferroni).")

    st.markdown("### Traffic and PM2.5")
    lag = hyp["traffic_pm25_lag"]
    c3, c4 = st.columns(2)
    with c3:
        hourly = df.groupby("hour", as_index=False).agg(mean_pce=("pce_volume", "mean"), mean_pm25=("pm2_5", "mean"))
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, subplot_titles=("Traffic volume (PCE per frame)", "PM2.5 (µg/m³)"))
        fig2.add_trace(go.Bar(x=hourly["hour"], y=hourly["mean_pce"], marker_color=BLUE, hovertemplate="%{x}:00<br>PCE %{y:.1f}<extra></extra>"), row=1, col=1)
        fig2.add_trace(go.Scatter(x=hourly["hour"], y=hourly["mean_pm25"], mode="lines+markers", line={"color": ORANGE, "width": 2.5},
                                  hovertemplate="%{x}:00<br>PM2.5 %{y:.1f}<extra></extra>"), row=2, col=1)
        fig2.update_layout(showlegend=False)
        fig2.update_xaxes(dtick=1)
        fig2.update_xaxes(title_text="Hour of day", row=2, col=1)
        style(fig2, 380, legend_top=False)
        fig2.update_layout(margin={"t": 34})
        fig2.update_annotations(font={"size": 13, "color": INK}, x=0, xanchor="left")
        show(fig2, "pm_hour")
    with c4:
        if lag["status"] == "ok":
            lag_df = pd.DataFrame([{"lag": int(k), "Raw": v.get("r_raw"), "Daily cycle removed": v.get("r_deseason")} for k, v in lag["lags"].items()])
            lag_m = lag_df.melt(id_vars="lag", var_name="Series", value_name="Pearson r")
            fig_lag = px.bar(lag_m, x="lag", y="Pearson r", color="Series", barmode="group", color_discrete_map={"Raw": GREY, "Daily cycle removed": BLUE},
                             labels={"lag": "Hours PM2.5 is measured after traffic"})
            fig_lag.update_xaxes(dtick=1)
            fig_lag.add_hline(y=0, line_color=INK_SOFT, line_width=1)
            show(style(fig_lag, 380), "pm_lag")
        else:
            st.info("Not enough overlapping hours to test the traffic and PM2.5 relationship.")
    st.caption("Left: the two hourly patterns, each on its own scale. Right: grey bars include the daily cycle that traffic and PM2.5 share; "
               "blue bars remove each series' usual value for the hour, so they show whether an unusually busy hour is followed by unusually high PM2.5. "
               "PM2.5 is one city-wide series.")


def tab_types(df, master, clusters, anomalies, summary):
    cl = summary["clustering"]
    st.markdown(f"### {cl['chosen_k']} camera types from K-Means")
    lead("Cameras are grouped by how their traffic behaves, not by where they are. Names come from each group's most distinctive feature.")
    names = sorted(clusters["cluster_name"].dropna().unique().tolist())
    cmap = {n: CLUSTER_COLOURS[i % len(CLUSTER_COLOURS)] for i, n in enumerate(names)}
    agg_spec = {"Cameras": ("camera_id", "count"), "Mean congestion": ("mean_congestion", "mean"), "Peak volume (PCE)": ("peak_pce", "mean"),
                "Motorcycle share": ("motorcycle_share", "mean"), "Truck share": ("truck_share", "mean"), "Bus share": ("bus_share", "mean"),
                "Night ratio": ("night_ratio", "mean"), "AM/PM log ratio": ("am_pm_log_ratio", "mean")}
    for label, col in (("Km to rail station", "nearest_transit_km"), ("Km to centre", "dist_to_center_km")):
        if col in clusters.columns:
            agg_spec[label] = (col, "mean")
    prof = clusters.groupby("cluster_name", as_index=False).agg(**agg_spec).sort_values("Cameras", ascending=False)

    cols = st.columns(len(prof))
    for col, (_, r) in zip(cols, prof.iterrows()):
        with col.container(border=True):
            st.markdown(f'<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:{cmap[r["cluster_name"]]};margin-right:6px"></span>'
                        f'<b>{r["cluster_name"]}</b>', unsafe_allow_html=True)
            st.markdown(f"**{int(r['Cameras'])}** cameras  \nMean index **{r['Mean congestion']:.0f}**  \n"
                        f"Motorcycles **{r['Motorcycle share']:.1%}**  \nTrucks **{r['Truck share']:.1%}**")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Type profiles (mean per camera)**")
        pct_cols = ["Motorcycle share", "Truck share", "Bus share"]
        table = prof.rename(columns={"cluster_name": "Camera type"}).copy()
        table[pct_cols] = table[pct_cols] * 100
        cfg = {c: st.column_config.NumberColumn(c, format="%.1f%%" if c in pct_cols else "%.2f") for c in table.columns if c not in ("Camera type", "Cameras")}
        st.dataframe(table, hide_index=True, column_config=cfg, **STRETCH)
    with c2:
        st.markdown("**How well separated are the groups?**")
        sil = pd.DataFrame({"k": [int(k.split("=")[1]) for k in cl["silhouette_by_k"]], "Silhouette": list(cl["silhouette_by_k"].values())})
        sil["Chosen"] = np.where(sil["k"] == cl["chosen_k"], "Chosen k", "Other k")
        fig_sil = px.bar(sil, x="k", y="Silhouette", color="Chosen", color_discrete_map={"Chosen k": BLUE, "Other k": GREY}, text_auto=".2f",
                         labels={"k": "Number of groups (k)"})
        fig_sil.update_traces(textposition="outside", cliponaxis=False)
        fig_sil.update_xaxes(dtick=1)
        show(style(fig_sil, 250), "sil")
    st.caption(f"Clustering inputs: {', '.join(cl['features'])}. Distance columns are shown for interpretation only. k chosen by: {cl['selection_rule']}. "
               "A silhouette near 0.2 means the groups overlap: read them as tendencies, not hard classes.")

    an = summary["anomalies"]
    st.markdown("### Unusual frames")
    lead(f"Isolation Forest flags a fixed {an['contamination_setting']:.0%} of frames ({an['total']:,}; {an['busier_than_usual']:,} busier than usual), "
         "so the count is a setting. The ranking is the result.")
    direction = choice(st, "Show", ["All", "Busier than usual", "Quieter than usual"], "an_dir")
    view = anomalies[anomalies["camera_id"].isin(df["camera_id"].unique())]
    if direction != "All" and "congestion_residual" in view.columns:
        view = view[view["congestion_residual"] > 0] if direction.startswith("Busier") else view[view["congestion_residual"] <= 0]
    cols_show = [c for c in ["location_name", "camera_id", "timestamp", "congestion_index", "expected_congestion", "congestion_residual", "rain"]
                 if c in view.columns]
    st.dataframe(
        view[cols_show].head(50), hide_index=True, height=388, **STRETCH,
        column_config={
            "location_name": st.column_config.TextColumn("Location", width="large"), "camera_id": st.column_config.TextColumn("Camera", width="small"),
            "timestamp": st.column_config.DatetimeColumn("Time", format="ddd D MMM, HH:mm"),
            "congestion_index": st.column_config.NumberColumn("Observed index", format="%.0f"),
            "expected_congestion": st.column_config.NumberColumn("Usual for the hour", format="%.0f"),
            "congestion_residual": st.column_config.NumberColumn("Difference", format="%+.0f"),
            "rain": st.column_config.NumberColumn("Rain (mm/h)", format="%.1f"),
        })
    st.caption("The 50 most unusual frames (by anomaly score) for the cameras in the current selection. Open the frames behind the top rows to see whether they are "
               "incidents, flooding or detection errors. To see one camera's flags on a timeline, use the Map & cameras tab.")


def tab_forecast(master, summary):
    fc = summary["forecasting"]
    if fc.get("status") != "ok":
        st.info("Forecasting was skipped: not enough rows for a chronological train/test split.")
        return
    st.markdown("### How predictable is the Congestion Index?")
    lead(f"Trained on frames up to {fc['train_period_end'][:16].replace('T', ' ')} ({fc['n_train']:,} rows) and tested on the later {fc['n_test']:,} rows, "
         f"so the model never sees the future. Median gap between frames: {summary['pipeline_info'].get('median_obs_gap_min', '?')} min.")
    res = pd.DataFrame(
        [{"Method": "Baseline: previous frame", "Kind": "Simple baseline", **fc["baselines"]["persistence"]},
         {"Method": "Baseline: usual value for the hour", "Kind": "Simple baseline", **fc["baselines"]["seasonal_profile"]},
         {"Method": "Random Forest", "Kind": "Model", **fc["models"]["random_forest"]},
         {"Method": "HistGradientBoosting", "Kind": "Model", **fc["models"]["hist_gradient_boosting"]}])
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Error on the test period (lower is better)**")
        fig = px.bar(res, x="MAE", y="Method", orientation="h", color="Kind", text="MAE", color_discrete_map={"Simple baseline": GREY, "Model": BLUE},
                     hover_data={"RMSE": ":.2f", "R2": ":.3f"}, labels={"MAE": "Mean absolute error (index points)", "Method": ""})
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis={"categoryorder": "total descending"})
        style(fig, 280)
        fig.update_xaxes(showgrid=True, gridcolor=GRID, range=[0, float(res["MAE"].max()) * 1.15])
        fig.update_yaxes(showgrid=False)
        fig.update_layout(margin={"l": label_margin(res["Method"])}, legend={"xref": "container", "x": 0.0})
        show(fig, "fc_mae")
        gain = fc["mae_improvement_vs_best_baseline_pct"]
        msg = (f"The best model beats the best simple baseline by **{gain:+.1f}%**. "
               + ("Most of what can be predicted is already in each camera's usual hourly pattern." if gain < 5
                  else "Recent frames and weather add real information beyond the usual hourly pattern."))
        st.info(msg)
        with st.expander("Full metrics table"):
            st.dataframe(res.drop(columns="Kind"), hide_index=True, **STRETCH)
    with c2:
        st.markdown("**What the model relies on (Random Forest importance)**")
        nice = {"expected_congestion": "Usual value for the hour", "rolling_3step_congestion": "Mean of last 3 frames", "prev_congestion": "Previous frame",
                "obs_gap_min": "Minutes since previous frame", "nearest_transit_km": "Km to rail station", "dist_to_center_km": "Km to centre",
                "temperature_2m": "Temperature", "relative_humidity_2m": "Humidity", "rain": "Rain", "district_population": "District population"}
        imp = pd.DataFrame(list(fc["feature_importance_random_forest"].items()), columns=["Feature", "Importance"]).head(8)
        imp["Feature"] = imp["Feature"].map(lambda f: nice.get(f, f.replace("_", " ")))
        fig_imp = px.bar(imp, x="Importance", y="Feature", orientation="h", text="Importance", labels={"Feature": ""})
        fig_imp.update_traces(marker_color=BLUE, texttemplate="%{text:.2f}", textposition="outside", cliponaxis=False)
        fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
        style(fig_imp, 330, legend_top=False)
        fig_imp.update_xaxes(range=[0, float(imp["Importance"].max()) * 1.15])
        fig_imp.update_yaxes(showgrid=False)
        fig_imp.update_layout(margin={"l": label_margin(imp["Feature"])})
        show(fig_imp, "fc_imp")

    st.markdown("### Try it: what-if tool")
    bundle = load_model()
    if bundle is None:
        st.info("Model file not found. Run `run_pipeline.py` to create it.")
        return
    lead("Pick a camera and a situation. The model estimates the Congestion Index and compares it with what is usual for that camera at that hour.")
    labels = master.drop_duplicates("camera_id").set_index("camera_id")["location_name"].astype(str).to_dict()
    with st.container(border=True):
        s0, s1, s2 = st.columns([3, 1, 2])
        sim_cam = s0.selectbox("Camera", sorted(labels, key=lambda c: labels[c]), format_func=lambda c: f"{labels.get(c, '')}  ·  {c}", key="sim_cam")
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        sim_dow = s1.selectbox("Day", list(range(7)), format_func=lambda d: day_names[d], index=4, key="sim_dow")
        h_min, h_max = int(master["hour"].min()), int(master["hour"].max())
        sim_hour = s2.slider("Hour", h_min, h_max, min(max(18, h_min), h_max), format="%d:00", key="sim_hour")
        cam_rows = master[master["camera_id"] == sim_cam]
        usual = cam_rows[(cam_rows["hour"] == sim_hour) & (cam_rows["is_weekend"] == int(sim_dow >= 5))]["congestion_index"]
        usual_val = float(usual.median()) if len(usual) else float(cam_rows["congestion_index"].median())
        s3, s4 = st.columns(2)
        sim_rain = s3.slider("Rain (mm/h)", 0.0, 25.0, 0.0, 0.5, key="sim_rain")
        sim_prev = s4.slider("Congestion Index in the previous frame", 0, 100, int(round(usual_val)), key=f"sim_prev_{sim_cam}_{sim_dow}_{sim_hour}",
                             help="Starts at the usual value for this camera and hour.")

        row = dict(bundle["feature_defaults"])
        for col in bundle["features"]:  # camera's own static values (distance to transit, district population, ...)
            if col in cam_rows.columns and cam_rows[col].nunique(dropna=True) == 1:
                row[col] = float(cam_rows[col].dropna().iloc[0])
        row.update({
            "hour_sin": np.sin(2 * np.pi * sim_hour / 24.0), "hour_cos": np.cos(2 * np.pi * sim_hour / 24.0),
            "dow_sin": np.sin(2 * np.pi * sim_dow / 7.0), "dow_cos": np.cos(2 * np.pi * sim_dow / 7.0),
            "is_weekend": int(sim_dow >= 5), "is_rush_hour": int(sim_hour in [7, 8, 9, 17, 18, 19]), "rain": sim_rain,
            "expected_congestion": usual_val, "prev_congestion": sim_prev, "rolling_3step_congestion": sim_prev,
        })
        X = pd.DataFrame([row])[bundle["features"]]
        pred = float(np.clip(bundle["model"].predict(X)[0], 0, 100))
        m1, m2, m3 = st.columns([1, 1, 2])
        metric(m1, "Predicted Congestion Index", f"{pred:.0f} / 100", f"{pred - usual_val:+.1f} vs usual")
        metric(m2, "Usual at this hour", f"{usual_val:.0f} / 100")
        with m3:
            fig_g = go.Figure()
            fig_g.add_trace(go.Bar(x=[pred], y=[""], orientation="h", marker_color=BLUE, width=0.5, hovertemplate="Predicted %{x:.0f}<extra></extra>"))
            fig_g.add_vline(x=usual_val, line_color=INK, line_width=2, line_dash="dot", annotation_text="usual", annotation_position="top")
            fig_g.update_xaxes(range=[0, 100], title_text="", dtick=25, showgrid=True, gridcolor=GRID)
            fig_g.update_yaxes(showticklabels=False)
            fig_g.update_layout(showlegend=False)
            style(fig_g, 120, legend_top=False)
            fig_g.update_layout(margin={"l": 10, "r": 20, "t": 26, "b": 30})
            show(fig_g, "sim_bar")
    st.caption(f"Model: {bundle['model_name'].replace('_', ' ')}. Temperature and humidity are held at their median. "
               f"Typical error is about ±{fc['models'][fc['best_model']]['MAE']:.0f} index points, and this is an estimate from one week of images, not a causal simulation.")


def tab_data_method(audit, summary):
    st.markdown("### Image quality check (Component 1)")
    lead("Every image is checked before vehicles are counted. Unusable frames are dropped; difficult frames are kept and labelled so their effect can be measured.")
    label_map = {"valid_clear": "Kept: clear", "flagged_low_light": "Kept: low light", "flagged_high_glare": "Kept: high glare",
                 "flagged_wet_reflection": "Kept: wet reflection", "dropped_dark_blank": "Dropped: dark / blank", "dropped_blurry": "Dropped: blurry",
                 "dropped_corrupt": "Dropped: corrupt", "dropped_low_res": "Dropped: low resolution", "dropped_duplicate": "Dropped: frozen duplicate",
                 "dropped_placeholder": "Dropped: offline placeholder", "dropped_no_timestamp": "Dropped: no timestamp"}
    q_df = pd.DataFrame([{"Status": lab, "Frames": int(audit[col].sum())} for col, lab in label_map.items() if col in audit.columns])
    q_df = q_df[q_df["Frames"] > 0]
    q_df["Outcome"] = np.where(q_df["Status"].str.startswith("Kept"), "Kept", "Dropped")
    total = int(q_df["Frames"].sum())
    kept = int(q_df.loc[q_df["Outcome"] == "Kept", "Frames"].sum())
    k1, k2, k3 = st.columns(3)
    metric(k1, "Images checked", f"{total:,}", "100%")
    metric(k2, "Kept", f"{kept:,}", f"{100 * kept / max(total, 1):.2f}%")
    metric(k3, "Dropped", f"{total - kept:,}", f"{100 * (total - kept) / max(total, 1):.2f}%")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Frames by quality status (log scale)**")
        fig_q = px.bar(q_df, x="Frames", y="Status", orientation="h", color="Outcome", color_discrete_map={"Kept": GOOD, "Dropped": CRITICAL}, text="Frames", log_x=True)
        fig_q.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
        fig_q.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
        style(fig_q, 300)
        fig_q.update_xaxes(showgrid=True, gridcolor=GRID, range=[0, np.log10(max(total, 10)) + 0.7])
        fig_q.update_yaxes(showgrid=False)
        fig_q.update_layout(margin={"l": label_margin(q_df["Status"])})
        show(fig_q, "quality")
    with c2:
        st.markdown("**Cameras that lost the most frames**")
        worst = audit.sort_values("retained_rate_pct").head(8)
        show_cols = [c for c in ["location_name", "retained_images", "retained_rate_pct"] if c in worst.columns]
        st.dataframe(worst[show_cols], hide_index=True, height=300, **STRETCH, column_config={
            "location_name": st.column_config.TextColumn("Location", width="medium"),
            "retained_images": st.column_config.NumberColumn("Kept", format="%d", width="small"),
            "retained_rate_pct": st.column_config.NumberColumn("Kept %", format="%.1f%%", width="small")})
    st.caption("The scale is logarithmic because almost all frames are clear. Frozen duplicate = byte-identical to an earlier frame of the same camera; "
               "offline placeholder = identical image served by several cameras.")

    st.markdown("### Is YOLO counting correctly?")
    val = summary.get("detection_validation", {})
    if val.get("status") == "ok":
        vrows = [{"Class": c, **m} for c, m in val["per_class"].items()] + [{"Class": "PCE volume", **{k: v for k, v in val["pce"].items() if k != "pearson_r"}}]
        st.dataframe(pd.DataFrame(vrows), hide_index=True, **STRETCH)
        st.caption(f"{val['n_frames']} manually counted frames. MAE and bias are in vehicles per frame (YOLO minus manual); "
                   f"PCE correlation with manual counts r = {val['pce']['pearson_r']}.")
    elif val.get("status") == "not_filled_in":
        st.warning(f"**Not checked yet.** {val['n_frames_available']} sample frames are waiting in `{SAMPLES_DIR}`. Count the vehicles by eye, type the numbers into "
                   "the `manual_*` columns of `data/processed/detection_validation_sample.csv`, and re-run the pipeline. YOLO's error will then appear here.")
    else:
        st.info("No validation sheet yet (it is created when the pipeline runs on real images).")
    sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))[:4] if SAMPLES_DIR.exists() else []
    if sample_files:
        for col, f in zip(st.columns(4), sample_files):
            col.image(str(f), caption=f"Camera {f.stem.split('__')[0]}", **STRETCH)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Extra data sources")
        prov = summary.get("external_data_provenance", {})
        desc = {"weather": ("Open-Meteo Historical Weather API", "Hourly rain, temperature, humidity"),
                "air_quality": ("Open-Meteo Air Quality API", "Hourly PM2.5, PM10, NO₂"),
                "osm_pois": ("OpenStreetMap Overpass API", "Rail stations and universities near each camera"),
                "districts": ("Wikipedia (scraped with BeautifulSoup)", "District names, population, centres")}
        src = [{"Source": desc.get(k, (k, ""))[0], "Used for": desc.get(k, (k, ""))[1], "This run": v} for k, v in prov.items()]
        if src:
            st.table(pd.DataFrame(src).set_index("Source"))
            st.caption("live = fetched from the source during this run. cache = reused from an earlier fetch. synthetic = placeholder, not real data.")
    with c4:
        st.markdown("### Limitations")
        st.markdown(
            "- Weather and PM2.5 are single city-wide hourly series; Bangkok rain is local, so some cameras are labelled rainy while dry.\n"
            "- A frame is a snapshot. The Congestion Index measures how full the camera view is, not speed or travel time.\n"
            "- YOLOv8 is pretrained on COCO, not tuned to Bangkok (tuk-tuks, dense motorcycles, low-resolution night frames).\n"
            "- Districts are assigned by nearest centre. The image period is short, so weekly and seasonal patterns cannot be separated."
        )

    st.markdown("### Gen AI usage disclosure")
    st.table(pd.DataFrame(GENAI_DISCLOSURE).set_index("Where"))


# --------------------------------------------------------------------------- page
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Bangkok CCTV Traffic Intelligence")

    if not (MASTER_PATH.exists() or MASTER_PARQUET.exists()) or not SUMMARY_PATH.exists():
        st.error("Processed datasets not found. Run the pipeline first:\n\n`python run_pipeline.py --mode real --images-dir ./cctv_images --camera-info ./cctv_info.csv`")
        st.stop()

    master, clusters, audit, anomalies, summary = load_datasets()
    period, prov = summary["period"], summary.get("external_data_provenance", {})
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    n_live = sum(1 for v in prov.values() if v == "live")
    synthetic = summary.get("synthetic_external_sources") or []
    chips([
        ("Period", f"{start:%d %b} – {end:%d %b %Y}", ""),
        ("Cameras", f"{summary['total_cameras']}", ""),
        ("Images", f"{summary['total_raw_images_audited']:,}", ""),
        ("Traffic data", "simulated" if summary.get("is_simulated_traffic") else "real BMA images", "warn" if summary.get("is_simulated_traffic") else "ok"),
        ("Extra sources", f"{n_live} of {len(prov)} live" if prov else "none", "warn" if synthetic else "ok"),
    ])

    if summary.get("is_simulated_traffic"):
        st.error("**DEMO MODE: the traffic data on this page is simulated.** Rain and PM2.5 effects are planted by the simulator. "
                 "Use this to rehearse the dashboard, not as project findings. Run the pipeline with `--mode real` for the real analysis.")
    elif synthetic:
        st.warning(f"External sources replaced by synthetic placeholders in this run: **{', '.join(synthetic)}**. Re-run with internet access before presenting.")

    df = sidebar_filters(master, summary)
    if df.empty:
        st.warning("No frames match the current filters. Widen the selection or press **Reset filters** in the sidebar.")
        st.stop()

    t1, t2, t3, t4, t5, t6 = st.tabs(["Overview", "Map & cameras", "Time & weather", "Camera types", "Forecast", "Data & method"])
    with t1:
        tab_overview(df, master, summary)
    with t2:
        tab_map(df, master, anomalies)
    with t3:
        tab_time_weather(df, summary)
    with t4:
        tab_types(df, master, clusters, anomalies, summary)
    with t5:
        tab_forecast(master, summary)
    with t6:
        tab_data_method(audit, summary)


if __name__ == "__main__":
    main()
