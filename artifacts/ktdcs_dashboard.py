import os
import sys
from pathlib import Path

os.environ.setdefault("NP_OFFLINE", "1")
os.environ.setdefault("NP_SKIP_CSV_REFRESH", "1")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "20240913_NP_Integration" / "Trained_Model"))
from np_mpc_gso import MPCPicker  # noqa: E402

MAKEUP_DIR = ROOT / "artifacts" / "pm" / "makeup_water"
MAKEUP_CASE_PARQUET = MAKEUP_DIR / "dashboard_cases.parquet"
CHILLER_PARQUET = ROOT / "artifacts" / "pm" / "chiller_condition" / "dashboard_units.parquet"

CHILLER_PAGES = {
    "Chiller Oil Temp": "temp",
    "Chiller Oil Pressure": "dp",
    "Chiller Current": "fla",
}
PAGE_QUERY = {
    "makeup": "Makeup Water",
    "oil_temp": "Chiller Oil Temp",
    "oil_press": "Chiller Oil Pressure",
    "current": "Chiller Current",
}

CSV_PATH = (
    ROOT
    / "artifacts"
    / "analysis"
    / "p1_capacity_half"
    / "known_schedule"
    / "out"
    / "np_monthly_chiller_preparation_new_mpc.csv"
)
FORECAST_2027_CSV = (
    ROOT
    / "artifacts"
    / "analysis"
    / "p1_capacity_half"
    / "known_schedule"
    / "out"
    / "np_2027_hko_peak_forecast.csv"
)
HOURLY_CACHE_PATH = (
    ROOT
    / "artifacts"
    / "analysis"
    / "p1_capacity_half"
    / "known_schedule"
    / "out"
    / "np_2026_hourly_cache.csv"
)

# Real 2026 monthly peak timestamps from NP Chiller Cooling Supply.csv
PEAK_TIME_2026 = {
    "2026-01": "2026-01-27 15:00",
    "2026-02": "2026-02-16 15:00",
    "2026-03": "2026-03-30 15:00",
    "2026-04": "2026-04-21 12:00",
    "2026-05": "2026-05-29 14:00",
    "2026-06": "2026-06-02 11:00",
    "2026-07": "2026-07-13 13:00",
    "2026-08": "2026-08-17 11:00",
    "2026-09": "2026-09-29 11:00",
    "2026-10": "2026-10-13 15:00",
    "2026-11": "2026-11-05 14:00",
    "2026-12": "2026-12-01 17:00",
}

st.set_page_config(
    page_title="KTDCS Risk Management",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Clean Light-Theme CSS matching Slide 15 of the PowerPoint Dashboard
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
header[data-testid="stHeader"],
div[data-testid="stToolbar"],
div[data-testid="stDecoration"],
#MainMenu,
footer {
    display: none !important;
}

.stApp {
    background-color: #f3f6fa;
    color: #0f172a;
}
.block-container {
    padding-top: 0.75rem !important;
    padding-bottom: 1.0rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
    max-width: 100%;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #1b2638 !important;
    min-width: 205px !important;
    max-width: 215px !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.1rem !important;
}
section[data-testid="stSidebar"] * {
    color: #cbd5e1;
}
.sidebar-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #ffffff !important;
    line-height: 1.2;
}
.sidebar-subtitle {
    font-size: 0.78rem;
    color: #94a3b8 !important;
    margin-bottom: 1.2rem;
}
.sidebar-section {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #64748b !important;
    margin-bottom: 0.45rem;
}
.nav-active {
    background-color: #2574b8;
    color: #ffffff !important;
    padding: 0.5rem 0.8rem;
    border-radius: 6px;
    font-size: 0.86rem;
    font-weight: 600;
}
.case-why {
    font-size: 0.82rem;
    color: #334155;
    line-height: 1.45;
    margin: 0.15rem 0 0.45rem 0;
}
.status-banner-alert {
    background-color: #fef2f2;
    border: 1px solid #fecaca;
    border-radius: 6px;
    padding: 0.58rem 0.9rem;
    font-size: 0.92rem;
    color: #991b1b;
    margin: 0.55rem 0 0.65rem 0;
}
.status-banner-ok {
    background-color: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 6px;
    padding: 0.58rem 0.9rem;
    font-size: 0.92rem;
    color: #166534;
    margin: 0.55rem 0 0.65rem 0;
}
.status-banner-neutral {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 0.58rem 0.9rem;
    font-size: 0.92rem;
    color: #334155;
    margin: 0.55rem 0 0.65rem 0;
}
.flag-abnormal {
    color: #dc2626;
    font-weight: 600;
}
.flag-normal {
    color: #16a34a;
    font-weight: 600;
}
.flag-off {
    color: #64748b;
    font-weight: 600;
}
.ppt-table-lg {
    font-size: 0.84rem !important;
}
.ppt-table-lg th, .ppt-table-lg td {
    padding: 0.42rem 0.44rem !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    color: #e2e8f0 !important;
    font-size: 0.86rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button {
    background-color: #2574b8 !important;
    border: 1px solid #3b82c4 !important;
    color: #ffffff !important;
    width: 100%;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button p {
    color: #ffffff !important;
    font-weight: 600 !important;
}
.alert-modal-count {
    font-size: 0.92rem;
    color: #334155;
    margin-bottom: 0.55rem;
}
.sidebar-alert-note {
    font-size: 0.72rem;
    color: #94a3b8 !important;
    margin: 0.35rem 0 0.55rem 0;
}

/* Top header bar */
.top-header {
    background-color: #172d4c;
    color: #ffffff;
    padding: 0.72rem 1.15rem;
    border-radius: 6px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
}
.top-header .title {
    font-size: 1.3rem;
    font-weight: 700;
}
.top-header .meta {
    font-size: 0.8rem;
    color: #cbd5e1;
}

/* KPI Cards — equal height, single-line value */
.kpi-card {
    background-color: #ffffff;
    border: 1px solid #dbe4ef;
    border-radius: 6px;
    padding: 0.65rem 0.85rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    height: 92px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.kpi-blue   { border-left: 4px solid #2563eb; }
.kpi-amber  { border-left: 4px solid #d97706; }
.kpi-green  { border-left: 4px solid #16a34a; }
.kpi-red    { border-left: 4px solid #dc2626; }
.kpi-label {
    font-size: 0.74rem;
    color: #64748b;
    margin-bottom: 0.15rem;
    white-space: nowrap;
}
.kpi-value {
    font-size: clamp(1.0rem, 1.25vw, 1.24rem);
    font-weight: 700;
    color: #0f172a;
    line-height: 1.2;
    white-space: nowrap;
}
.kpi-sub {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 0.15rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* Bordered white cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #ffffff !important;
    border: 1px solid #d5dfec !important;
    border-radius: 6px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.card-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0f172a;
    margin-bottom: 0.3rem;
}
.blue-panel-header {
    background-color: #2574b8;
    color: #ffffff;
    padding: 0.5rem 0.8rem;
    border-radius: 5px;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
.panel-hint {
    font-size: 0.74rem;
    color: #64748b;
    margin-bottom: 0.4rem;
}

/* Clean PPT-style HTML table */
.ppt-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.78rem;
    color: #1e293b;
}
.ppt-table thead tr {
    background-color: #edf2f7;
    color: #475569;
    text-align: left;
}
.ppt-table th {
    padding: 0.40rem 0.48rem;
    font-weight: 600;
    border-bottom: 1px solid #cbd5e1;
    white-space: nowrap;
}
.ppt-table td {
    padding: 0.34rem 0.48rem;
    border-bottom: 1px solid #f1f5f9;
    white-space: nowrap;
}
.ppt-table tbody tr:hover {
    background-color: #f8fafc;
}
.ppt-table .num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.ppt-table .infeasible {
    color: #b91c1c;
    font-weight: 600;
}

/* Compact right-panel controls */
div[data-testid="stNumberInput"] label p {
    font-size: 0.73rem !important;
    color: #475569 !important;
    margin-bottom: 0 !important;
}
div[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #0f172a !important;
    padding: 0.2rem 0.45rem !important;
    font-size: 0.82rem !important;
    height: 1.9rem !important;
}
div[data-testid="stNumberInput"] [data-baseweb="input"] {
    border: 1px solid #cbd5e1 !important;
    border-radius: 5px !important;
    background-color: #ffffff !important;
}
div[data-testid="stNumberInput"] button {
    display: none !important;
}
div[data-testid="stCheckbox"] {
    margin-bottom: -0.5rem !important;
}
div[data-testid="stCheckbox"] label p {
    font-size: 0.76rem !important;
    color: #1e293b !important;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_mpc_picker() -> MPCPicker:
    picker = MPCPicker()
    picker._apply_table_median(None)
    return picker


@st.cache_data
def load_hourly_2026() -> pd.DataFrame:
    if HOURLY_CACHE_PATH.exists():
        df = pd.read_csv(HOURLY_CACHE_PATH, parse_dates=["ts"])
        df["ym"] = df["ts"].dt.strftime("%Y-%m")
        df["m_num"] = df["ts"].dt.month
        return df
    return pd.DataFrame(columns=["ts", "q_kw", "flow_lps", "ym", "m_num"])


@st.cache_data
def load_2027_forecast() -> pd.DataFrame:
    if FORECAST_2027_CSV.exists():
        return pd.read_csv(FORECAST_2027_CSV)
    return pd.DataFrame()


@st.cache_data
def load_scenario_df(scenario: str) -> pd.DataFrame:
    """Return 12-month DataFrame for the selected forecast scenario."""
    if scenario.startswith("2027 HKO") and FORECAST_2027_CSV.exists():
        f27 = load_2027_forecast().copy()
        is_p90 = "P90" in scenario
        f27["peak_q_MW"] = f27["p90_mw"] if is_p90 else f27["p50_mw"]
        f27["design_q_MW"] = f27["peak_q_MW"]
        f27["wx_tmax"] = f27["p90_Tmax"] if is_p90 else f27["p50_Tmax"]
        f27["wx_rh"] = f27["p90_RH"] if is_p90 else f27["p50_RH"]
        f27["wx_twb"] = f27["p90_Twb"] if is_p90 else f27["p50_Twb"]
        return f27
    df26 = load_base_months().copy()
    df26["wx_tmax"] = np.nan
    df26["wx_rh"] = np.nan
    df26["wx_twb"] = np.nan
    return df26


@st.cache_data
def load_base_months() -> pd.DataFrame:
    if CSV_PATH.exists():
        df = pd.read_csv(CSV_PATH)
        df26 = df[df["month"].str.startswith("2026-")].copy().reset_index(drop=True)
        if len(df26) == 12:
            df26["label"] = pd.to_datetime(df26["month"] + "-01").dt.strftime("%b")
            df26["peak_time"] = df26["month"].map(PEAK_TIME_2026).fillna(df26["month"] + "-15 14:00")
            return df26
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    months_str = [f"2026-{i:02d}" for i in range(1, 13)]
    peak_mw = [20.78, 28.93, 32.58, 41.96, 57.31, 56.82, 55.82, 59.18, 57.92, 55.47, 46.10, 32.47]
    design_mw = [round(v * 1.05, 2) for v in peak_mw]
    tc = [19.8, 20.4, 21.4, 24.5, 24.9, 25.7, 25.7, 25.3, 25.1, 23.0, 21.3, 22.9]
    dt10 = [5.14, 5.62, 5.80, 6.35, 6.71, 6.65, 6.64, 7.24, 6.61, 6.45, 6.59, 6.25]
    return pd.DataFrame(
        {
            "month": months_str,
            "label": labels,
            "peak_q_MW": peak_mw,
            "design_q_MW": design_mw,
            "tc_med_C": tc,
            "dt_p10_C": dt10,
            "peak_time": [PEAK_TIME_2026[m] for m in months_str],
        }
    )


def render_kpi(col, label: str, value: str, sub: str, accent: str = "blue") -> None:
    col.markdown(
        f"""
        <div class="kpi-card kpi-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def plot_peak_capacity_mpc(
    rows: list[dict],
    threshold_mw: float,
    selected_month: str | None = None,
    is_forecast: bool = True,
    demand_pct: float = 0.0,
):
    """Graph 1 from np_monthly_chiller_preparation_new_mpc_lines.png."""
    x = np.arange(len(rows))
    labels = [r["Month"] for r in rows]
    y_meas = [r["peak_mw"] for r in rows]
    y_des = [r["design_mw"] for r in rows]
    y_cap = [r["cap_mw"] for r in rows]

    fig, ax = plt.subplots(figsize=(8.8, 2.75), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    if selected_month in labels:
        si = labels.index(selected_month)
        ax.axvspan(si - 0.38, si + 0.38, color="#2574b8", alpha=0.10, zorder=0)

    base_lbl = "2027 HKO forecast peak" if is_forecast else "Monthly peak (measured)"
    des_lbl = f"Design peak ({demand_pct:+.1f}%)" if abs(demand_pct) > 1e-6 else "Design peak (with overrides)"
    ax.plot(x, y_meas, "o-", color="#1f4e79", lw=1.6, ms=4.2, label=base_lbl)
    ax.plot(x, y_des, "s-", color="#ed7d31", lw=1.6, ms=4.2, label=des_lbl)
    ax.plot(x, y_cap, "D--", color="#2e75b6", lw=1.4, ms=4.2, label="MPC combo capacity")
    ax.axhline(threshold_mw, color="#b91c1c", lw=1.2, linestyle="-", alpha=0.85)

    ymax = max(threshold_mw, max(y_cap + y_des)) * 1.18
    ax.text(
        len(x) - 0.15,
        threshold_mw + ymax * 0.015,
        f"threshold ({threshold_mw:.1f} MW)",
        color="#b91c1c",
        fontsize=7.5,
        va="bottom",
        ha="right",
    )

    for i, r in enumerate(rows):
        if r["n_ch"] > 0:
            dy = 5 if i % 2 == 0 else 11
            ax.annotate(
                f"{r['n_ch']}  {r['combo_short']}",
                (x[i], y_cap[i]),
                textcoords="offset points",
                xytext=(0, dy),
                ha="center",
                fontsize=6.2,
                color="#1f4e79",
            )
        else:
            ax.annotate(
                "INFEAS",
                (x[i], y_des[i]),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=6.5,
                color="#b91c1c",
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2, color="#475569")
    ax.set_ylabel("Cooling (MW)", fontsize=8.3, color="#475569")
    ax.tick_params(axis="y", labelsize=8, colors="#64748b")
    ax.set_ylim(0, ymax)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#cbd5e1")
    fig.tight_layout(pad=0.35)
    return fig


def plot_condenser_flow_mpc(rows: list[dict], sw_limit_lps: float):
    """Graph 3 from np_monthly_chiller_preparation_new_mpc_lines.png."""
    x = np.arange(len(rows))
    labels = [r["Month"] for r in rows]
    y_swp = [r["sw_lps"] for r in rows]
    y_cp = [r["cp_lps"] for r in rows]
    sw_limit_lps = float(sw_limit_lps)

    fig, ax = plt.subplots(figsize=(8.8, 2.45), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(x, y_swp, "o-", color="#1f4e79", lw=1.6, ms=4.2, label="Seawater condenser (SWP)")
    ax.plot(x, y_cp, "s-", color="#b45309", lw=1.6, ms=4.2, label="Tower condenser (CP/CT)")
    ax.axhline(sw_limit_lps, color="#b91c1c", lw=1.1, linestyle="--", alpha=0.8)

    ymax = max(max(y_cp + y_swp + [sw_limit_lps]) * 1.18, 500)
    ax.text(
        len(x) - 0.15,
        sw_limit_lps + ymax * 0.015,
        f"SWP limit ({sw_limit_lps:.0f} L/s)",
        color="#b91c1c",
        fontsize=7.3,
        va="bottom",
        ha="right",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2, color="#475569")
    ax.set_ylabel("Condenser flow (L/s)", fontsize=8.3, color="#475569")
    ax.tick_params(axis="y", labelsize=8, colors="#64748b")
    ax.set_ylim(-80, ymax)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="y", linestyle="--", alpha=0.28, color="#cbd5e1")
    fig.tight_layout(pad=0.35)
    return fig


def plot_month_zoom(hourly_df: pd.DataFrame, row: dict, view_mode: str = "Peak Day (24h)"):
    """Zoom-in chart for a selected month: Peak Day (24h) or Full Month (Daily Peaks)."""
    ym = row["ym"]
    m_num = int(ym.split("-")[1])
    cap_mw = row["cap_mw"]
    peak_ts = pd.to_datetime(row["Peak Time"])

    sub = hourly_df[hourly_df["m_num"] == m_num].copy()
    fig, ax1 = plt.subplots(figsize=(8.8, 2.55), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    ax1.set_facecolor("#ffffff")

    if sub.empty:
        ax1.text(0.5, 0.5, f"No hourly cache for {ym}", ha="center", va="center", color="#64748b")
        return fig

    raw_peak_mw = float(sub["q_kw"].max()) / 1000.0
    shape_scale = float(row["design_mw"]) / raw_peak_mw if raw_peak_mw > 0 else 1.0
    sub["q_des_mw"] = (sub["q_kw"] / 1000.0) * shape_scale
    sub["flow_s"] = sub["flow_lps"] * shape_scale
    hist_peak_ts = sub.loc[sub["q_des_mw"].idxmax(), "ts"]

    if view_mode == "Peak Day (24h)":
        day_df = sub[sub["ts"].dt.date == hist_peak_ts.date()].sort_values("ts")
        if day_df.empty:
            day_df = sub.iloc[:24]
        x = day_df["ts"].dt.hour.to_numpy()
        y_q = day_df["q_des_mw"].to_numpy()
        y_f = day_df["flow_s"].to_numpy()
        pk_x = int(hist_peak_ts.hour)
        pk_q = float(row["design_mw"])
        ax1.set_xticks(range(0, 24, 2))
        ax1.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=7.8, color="#475569")
        xlabel = f"Peak Day Profile ({ym}, peak ~{peak_ts.strftime('%H:%M')})"
    else:
        sub["day"] = sub["ts"].dt.day
        idx_max = sub.groupby("day")["q_des_mw"].idxmax()
        day_df = sub.loc[idx_max].sort_values("day")
        x = day_df["day"].to_numpy()
        y_q = day_df["q_des_mw"].to_numpy()
        y_f = day_df["flow_s"].to_numpy()
        pk_x = int(hist_peak_ts.day)
        pk_q = float(row["design_mw"])
        ax1.set_xticks(x[::2] if len(x) > 16 else x)
        ax1.set_xticklabels([str(d) for d in (x[::2] if len(x) > 16 else x)], fontsize=7.8, color="#475569")
        xlabel = f"Day of {row['Month']} ({ym})"

    l1 = ax1.plot(x, y_q, "o-", color="#ed7d31", lw=1.7, ms=4.0, label="Predicted demand (MW)")
    ax1.fill_between(x, y_q, color="#ed7d31", alpha=0.07)
    ax1.axvline(pk_x, color="#b91c1c", lw=1.2, linestyle="--", alpha=0.85)
    ax1.plot([pk_x], [pk_q], "o", color="#b91c1c", ms=7.0, zorder=5)
    ax1.annotate(
        f"Peak {peak_ts.strftime('%H:%M')}  ({pk_q:.2f} MW)",
        (pk_x, pk_q),
        textcoords="offset points",
        xytext=(6, 7),
        fontsize=7.6,
        color="#b91c1c",
        fontweight="bold",
    )

    lines = list(l1)
    if cap_mw > 0:
        l_cap = ax1.axhline(cap_mw, color="#2e75b6", lw=1.3, linestyle=":", label=f"MPC combo cap ({cap_mw:.1f} MW)")
        lines.append(l_cap)

    ax1.set_ylabel("Cooling Demand (MW)", fontsize=8.2, color="#c2410c")
    ax1.set_xlabel(xlabel, fontsize=8.0, color="#475569")
    ax1.tick_params(axis="y", labelsize=7.8, colors="#c2410c")
    ymax_q = max(max(y_q), cap_mw, pk_q) * 1.22
    ax1.set_ylim(0, max(ymax_q, 10))
    ax1.spines["top"].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.25, color="#cbd5e1")

    ax2 = ax1.twinx()
    l2 = ax2.plot(x, y_f, "s--", color="#1f4e79", lw=1.3, ms=3.4, alpha=0.85, label="CHW Flow (L/s)")
    ax2.set_ylabel("CHW Flow (L/s)", fontsize=8.2, color="#1f4e79")
    ax2.tick_params(axis="y", labelsize=7.8, colors="#1f4e79")
    ax2.set_ylim(0, max(max(y_f) * 1.28, 300))
    ax2.spines["top"].set_visible(False)

    all_lines = lines + list(l2)
    ax1.legend(
        all_lines,
        [ln.get_label() for ln in all_lines],
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=7.3,
    )
    fig.tight_layout(pad=0.35)
    return fig


def render_peak_summary_table(rows: list[dict]) -> str:
    trs = []
    for r in rows:
        cls = ' class="infeasible"' if r["n_ch"] == 0 else ""
        wx_txt = (
            f"{r['wx_tmax']:.1f}°C / {r['wx_rh']:.0f}% / {r['wx_twb']:.1f}°C"
            if pd.notna(r.get("wx_tmax"))
            else "-"
        )
        trs.append(
            f"<tr>"
            f"<td>{r['Month']}</td>"
            f"<td>{r['Peak Time']}</td>"
            f"<td>{wx_txt}</td>"
            f"<td class='num'>{r['design_mw']:.2f}</td>"
            f"<td class='num'>{int(round(r['chw_lps'])):,}</td>"
            f"<td class='num'>{int(round(r['sw_lps'])):,}</td>"
            f"<td class='num'>{int(round(r['cp_lps'])):,}</td>"
            f"<td{cls}>{r['combo_short'] if r['n_ch'] else 'Infeasible'}</td>"
            f"</tr>"
        )
    return (
        '<div style="overflow-x:auto;">'
        '<table class="ppt-table">'
        "<thead><tr>"
        "<th>Month</th>"
        "<th>Predicted Peak Time</th>"
        "<th>HKO Weather (Tmax/RH/Twb)</th>"
        "<th class='num'>Demand (MW)</th>"
        "<th class='num'>CHW (L/s)</th>"
        "<th class='num'>SWP (L/s)</th>"
        "<th class='num'>CP/CT (L/s)</th>"
        "<th>MPC Combo</th>"
        "</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        "</table></div>"
    )


def run_monthly_mpc(
    picker: MPCPicker,
    base_df: pd.DataFrame,
    avail_chillers: set[str],
    peak_kwr: float,
    sw_limit_lps: float,
    demand_pct: float = 5.0,
    month_override_mw: dict | None = None,
):
    """Pick monthly combos under available-machine + seawater flow limits.

    Measured monthly peaks are scaled so the highest month equals ``peak_kwr``.
    Design demand is that scaled peak times ``1 + demand_pct/100``.
    ``month_override_mw`` replaces one month's design demand (MW) outright.
    Seawater flow limit is hard: any catalogue combo whose SWP demand
    exceeds ``sw_limit_lps`` is dropped before min-n / min-kW selection.
    """
    base_peak_kw = float(base_df["peak_q_MW"].max()) * 1000.0
    scale = peak_kwr / base_peak_kw if base_peak_kw > 0 else 1.0
    uplift = 1.0 + float(demand_pct) / 100.0
    overrides = month_override_mw or {}
    sw_limit_lps = float(sw_limit_lps)

    rows = []
    for _, r in base_df.iterrows():
        raw_peak_mw = float(r["peak_q_MW"])
        q_meas = raw_peak_mw * 1000.0 * scale
        q_auto = q_meas * uplift
        manual = overrides.get(str(r["label"]))
        q_des = float(manual) * 1000.0 if manual is not None else q_auto
        dt_p10 = float(r["dt_p10_C"])
        f_req_lps = q_des / (4.18 * dt_p10)
        tc = float(r["tc_med_C"])

        picker._cur_tci = tc
        picker._cur_sea = tc
        de = picker._dest_energy(q_des)

        hits = []
        for j in range(len(picker.combos)):
            if picker.caps[j] < q_des:
                continue
            if picker.flow_caps[j] < f_req_lps:
                continue
            if not np.isfinite(de[j]):
                continue
            if not all(u in avail_chillers for u in picker.combos[j]):
                continue
            # Hard SWP limit from the dashboard input
            if float(picker.sea_flow[j]) > sw_limit_lps + 1e-6:
                continue
            hits.append(j)

        if not hits:
            combo = []
            cap_mw = 0.0
            sw_lps = 0.0
            cp_lps = 0.0
            est_kw = 0.0
        else:
            min_n = min(len(picker.combos[j]) for j in hits)
            # Allow min_n combos, plus min_n+1 all-big-chiller (2-*) combos
            # so 4 big CT units (2-2+2-4+2-5+2-6) can compete fairly with
            # 3-unit seawater combos without dragging in Room-1 small chillers.
            pool = [
                j
                for j in hits
                if len(picker.combos[j]) == min_n
                or (
                    len(picker.combos[j]) == min_n + 1
                    and all(u.startswith("2-") for u in picker.combos[j])
                )
            ]
            best = min(pool, key=lambda j: (float(de[j]), float(picker.caps[j]), j))
            combo = list(picker.combos[best])
            cap_mw = round(float(picker.caps[best]) / 1000.0, 2)
            sw_lps = round(float(picker.sea_flow[best]), 1)
            cp_lps = round(float(picker.cp_demand[best]), 1)
            est_kw = round(float(de[best]), 0)

        n_ch = len(combo)
        rows.append(
            {
                "ym": r["month"],
                "Month": r["label"],
                "Peak Time": r["peak_time"],
                "wx_tmax": r.get("wx_tmax", np.nan),
                "wx_rh": r.get("wx_rh", np.nan),
                "wx_twb": r.get("wx_twb", np.nan),
                "peak_mw": round(q_meas / 1000.0, 2),
                "auto_mw": round(q_auto / 1000.0, 2),
                "design_mw": round(q_des / 1000.0, 2),
                "manual": manual is not None,
                "hour_factor": (q_des / 1000.0) / raw_peak_mw if raw_peak_mw else uplift * scale,
                "cap_mw": cap_mw,
                "chw_lps": round(f_req_lps, 1),
                "sw_lps": sw_lps,
                "cp_lps": cp_lps,
                "combo_short": "+".join(combo),
                "n_ch": n_ch,
                "q_kw": q_des,
                "est_kw": est_kw,
                "scale": scale,
            }
        )
    return rows


MAKEUP_CASES = [
    {
        "id": "sp-20250424",
        "system": "SP CHW FET (2025-04-24)",
        "tag": "FET_SP_1_5_FM_01_FR",
        "window_label": "2025-04-24 12:30 – 17:30",
        "peak_lps": 5.8,
        "duration_min": 141,
        "threshold_lps": 0.5,
        "bound_note": "above SP p90 (74 min)",
        "context_val": "646 L/s | 71 kPa",
        "context_sub": "Steady plant, no chiller switch",
        "status_sub": "Leak / valve suspect",
        "banner": "Abnormal makeup fill (141 min at ~5.3 L/s, above SP 74 min p90). CHW flow and pressure stayed steady with no chiller switch — leak / valve suspect.",
        "start": "2025-04-24 13:45:00",
        "end": "2025-04-24 16:03:00",
        "pressure_name": "Plant pressure (kPa)",
    },
    {
        "id": "sp-20231015",
        "system": "SP CHW FET (2023-10-15)",
        "tag": "FET_SP_1_5_FM_01_FR",
        "window_label": "2023-10-15 00:00 – 04:30",
        "peak_lps": 6.8,
        "duration_min": 126,
        "threshold_lps": 0.5,
        "bound_note": "above SP p90 (74 min)",
        "context_val": "434 L/s | 123 kPa",
        "context_sub": "Overnight, WCC-S-2-3 steady",
        "status_sub": "Leak / valve suspect",
        "banner": "Abnormal overnight fill (126 min at ~5.9 L/s, above SP 74 min p90). Only WCC-S-2-3 was running with stable pressure — leak / valve suspect.",
        "start": "2023-10-15 01:15:00",
        "end": "2023-10-15 03:18:00",
        "pressure_name": "Plant pressure (kPa)",
    },
    {
        "id": "sp-20231025",
        "system": "SP CHW FET (2023-10-25)",
        "tag": "FET_SP_1_5_FM_01_FR",
        "window_label": "2023-10-25 08:00 – 12:00",
        "peak_lps": 7.1,
        "duration_min": 72,
        "threshold_lps": 0.5,
        "bound_note": "Loop-8 return drop -244 kPa",
        "context_val": "567 L/s | 341→97 kPa",
        "context_sub": "Loop-8 return pressure crash",
        "status_sub": "Network pressure drop",
        "banner": "Abnormal fill triggered by Loop-8 return pressure crash (341 → 97 kPa at 09:30). Makeup jumped to ~6.5 L/s and ran 72 min while pressure recovered.",
        "start": "2023-10-25 09:27:00",
        "end": "2023-10-25 11:03:00",
        "pressure_name": "Loop-8 return (kPa)",
    },
    {
        "id": "np-20240417",
        "system": "NP CHW FET (2024-04-17)",
        "tag": "FET_N_1_FM_01_FR",
        "window_label": "2024-04-17 08:30 – 13:00 (15m mean)",
        "peak_lps": 2.0,
        "duration_min": 120,
        "threshold_lps": 1.2,
        "bound_note": "above NP switch p90 (15 min)",
        "context_val": "1,300 L/s | 239 kPa",
        "context_sub": "WCC-N-2-1 → 2-4 switchover",
        "status_sub": "Extended switchover",
        "banner": "Abnormal extended switchover fill (120 min vs NP ≤15 min normal switchover). WCC-N-2-1→2-4 switch explains the start, not the 2-hour tail.",
        "start": "2024-04-17 09:42:00",
        "end": "2024-04-17 11:39:00",
        "pressure_name": "Plant dP (kPa)",
    },
]


@st.cache_data
def load_makeup_case_windows() -> pd.DataFrame:
    if not MAKEUP_CASE_PARQUET.exists():
        return pd.DataFrame()
    df = pd.read_parquet(MAKEUP_CASE_PARQUET)
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def plot_makeup_trend(win: pd.DataFrame, case: dict):
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(13.2, 4.5),
        sharex=True,
        dpi=135,
        gridspec_kw={"height_ratios": [1.85, 1.0], "hspace": 0.16},
    )
    fig.patch.set_facecolor("#ffffff")
    t0 = pd.Timestamp(case["start"])
    t1 = pd.Timestamp(case["end"])
    thr = float(case["threshold_lps"])

    # Top panel: Makeup water flow trend with threshold line (matching reference slide)
    ax1.set_facecolor("#ffffff")
    ax1.axvspan(t0, t1, color="#fee2e2", alpha=0.75, zorder=0, label="Flagged fill window")
    ax1.plot(
        win["ts"],
        win["makeup_plot"],
        color="#1d5f8a",
        lw=2.0,
        marker="o",
        markersize=3.2,
        markevery=max(1, len(win) // 28),
        label="Makeup flow (L/s)",
    )
    ax1.axhline(thr, color="#991b1b", lw=1.5, ls="-", zorder=2)
    ax1.text(
        win["ts"].iloc[-1],
        thr,
        f"  threshold ({thr:.1f} L/s)",
        color="#991b1b",
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="right",
    )
    ax1.set_ylabel("Makeup (L/s)", fontsize=10.5, color="#0f172a")
    ax1.tick_params(labelsize=9.5, labelbottom=False)
    ax1.grid(True, axis="y", color="#e2e8f0", lw=0.65)
    ax1.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=9.5)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # Bottom panel: CHW flow (left) and Pressure / dP (right) context
    ax2.set_facecolor("#ffffff")
    ax2.axvspan(t0, t1, color="#fee2e2", alpha=0.55, zorder=0)
    l1 = ax2.plot(win["ts"], win["chw_flow"], color="#2563eb", lw=1.5, label="CHW flow (L/s)")
    ax2.set_ylabel("CHW flow (L/s)", fontsize=10.0, color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb", labelsize=9.5)
    ax2.tick_params(axis="x", labelsize=9.5)
    ax2.grid(True, axis="y", color="#e2e8f0", lw=0.6)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    l2 = ax2r.plot(win["ts"], win["pressure_plot"], color="#d97706", lw=1.5, ls="--", label=case["pressure_name"])
    ax2r.set_ylabel(case["pressure_name"], fontsize=10.0, color="#b45309")
    ax2r.tick_params(axis="y", labelcolor="#b45309", labelsize=9.5)
    ax2r.spines["top"].set_visible(False)

    lines = l1 + l2
    ax2.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="lower left",
        frameon=True,
        facecolor="#ffffff",
        framealpha=0.92,
        edgecolor="#e2e8f0",
        fontsize=9.0,
        ncol=2,
    )
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=1))

    fig.subplots_adjust(left=0.065, right=0.935, top=0.95, bottom=0.11)
    return fig


def render_makeup_page() -> None:
    windows = load_makeup_case_windows()
    if windows.empty:
        st.error("Make-up case windows are missing: artifacts/pm/makeup_water/dashboard_cases.parquet")
        return

    if "makeup_case_idx" not in st.session_state:
        st.session_state.makeup_case_idx = 0
    case = MAKEUP_CASES[st.session_state.makeup_case_idx]

    st.markdown(
        '<div class="top-header"><div class="title">Makeup Water</div>'
        f'<div class="meta">Abnormal case replay &nbsp;&nbsp;|&nbsp;&nbsp; Window: {case["window_label"]}</div></div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4, gap="small")
    render_kpi(
        k1,
        f"{case['system'].split(' (')[0]} (peak)",
        f"{case['peak_lps']:.1f} L/s",
        case["tag"],
        "blue",
    )
    render_kpi(
        k2,
        "Fill duration",
        f"{case['duration_min']} min",
        case["bound_note"],
        "blue",
    )
    render_kpi(
        k3,
        "CHW flow | Pressure",
        case["context_val"],
        case["context_sub"],
        "amber",
    )
    render_kpi(
        k4,
        "Status",
        "ABNORMAL",
        case["status_sub"],
        "red",
    )

    st.markdown(
        f'<div class="status-banner-alert">{case["banner"]}</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        h_left, h_right = st.columns([2.1, 1.0], gap="small")
        with h_left:
            st.markdown(
                f'<div class="card-title" style="font-size:1.05rem;padding-top:0.25rem;">'
                f'Make-up water flow trend | {case["window_label"]}</div>',
                unsafe_allow_html=True,
            )
        with h_right:
            labels = [f"{c['system']} — {c['status_sub']}" for c in MAKEUP_CASES]
            sel = st.selectbox(
                "Abnormal case",
                labels,
                index=st.session_state.makeup_case_idx,
                label_visibility="collapsed",
            )
            new_idx = labels.index(sel)
            if new_idx != st.session_state.makeup_case_idx:
                st.session_state.makeup_case_idx = new_idx
                st.rerun()

        win = windows[windows["case_id"] == case["id"]].sort_values("ts")
        fig = plot_makeup_trend(win, case)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    b_left, b_right = st.columns([1.62, 1.0], gap="medium")
    with b_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title" style="font-size:1.02rem;">Per-system / abnormal case indication</div>',
                unsafe_allow_html=True,
            )
            trs = []
            for i, c in enumerate(MAKEUP_CASES):
                bg = ' style="background:#eff6ff;"' if i == st.session_state.makeup_case_idx else ""
                trs.append(
                    f"<tr{bg}>"
                    f"<td><b>{c['system']}</b></td>"
                    f"<td>{c['tag']}</td>"
                    f"<td class='num'>{c['peak_lps']:.1f} L/s</td>"
                    f"<td class='num'>{c['duration_min']} min</td>"
                    f"<td class='num'>{c['threshold_lps']:.1f} L/s</td>"
                    f"<td class='flag-abnormal'>Abnormal</td>"
                    "</tr>"
                )
            st.markdown(
                '<div style="overflow-x:auto;">'
                '<table class="ppt-table ppt-table-lg">'
                "<thead><tr>"
                "<th>System / Case</th><th>Tag</th><th class='num'>Peak</th>"
                "<th class='num'>Duration</th><th class='num'>Threshold</th><th>Flag</th>"
                "</tr></thead>"
                f"<tbody>{''.join(trs)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

    with b_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title" style="font-size:1.02rem;">Related inputs (ML framework)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div style="overflow-x:auto;">'
                '<table class="ppt-table ppt-table-lg">'
                "<thead><tr><th>Related param</th><th>Use / how to read</th></tr></thead>"
                "<tbody>"
                "<tr><td>Makeup flow (FET)</td><td>Primary signal vs red threshold</td></tr>"
                "<tr><td>CHW main flow</td><td>Load &amp; switchover context</td></tr>"
                "<tr><td>CHW pressure / dP</td><td>Pressure-drop / seepage context</td></tr>"
                "<tr><td>Fill duration</td><td>Normal &lt;74m (SP) / ≤15m (NP)</td></tr>"
                "</tbody></table></div>",
                unsafe_allow_html=True,
            )


@st.cache_data(show_spinner=False)
def load_chiller_condition() -> pd.DataFrame:
    if not CHILLER_PARQUET.exists():
        return pd.DataFrame()
    df = pd.read_parquet(CHILLER_PARQUET)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    hours = pd.to_numeric(df["running_hours"], errors="coerce")
    df["running_hours"] = hours.where((hours > 0) & (hours < 200_000))
    return df.sort_values(["unit", "Timestamp"])


def chiller_running_mask(df: pd.DataFrame) -> pd.Series:
    fla = pd.to_numeric(df["fla"], errors="coerce")
    oil_dp = pd.to_numeric(df["oil_dp"], errors="coerce")
    return (fla >= 10) | (oil_dp >= 50)


def chiller_metric_state(metric: str, value: float | None, running: bool) -> str:
    if value is None or pd.isna(value):
        return "missing"
    if metric == "temp":
        return "high" if value > 55 else "ok"
    if not running and metric in {"dp", "fla"}:
        return "off"
    if metric == "dp":
        if value < 160:
            return "low"
        if value > 280:
            return "high"
        return "ok"
    if value < 40:
        return "low"
    if value > 95:
        return "high"
    return "ok"


def chiller_reading(unit_df: pd.DataFrame, metric: str) -> tuple[float | None, bool, pd.Series | None]:
    if unit_df.empty:
        return None, False, None
    running_rows = unit_df.loc[chiller_running_mask(unit_df)]
    latest = unit_df.iloc[-1]
    currently_running = bool(chiller_running_mask(unit_df.tail(1)).iloc[0])
    if metric == "temp":
        temps = unit_df.dropna(subset=["oil_temp"])
        if temps.empty:
            return None, currently_running, latest
        row = temps.iloc[-1]
        return float(row["oil_temp"]), currently_running, row
    source = running_rows if not running_rows.empty else unit_df.iloc[0:0]
    col = "oil_dp" if metric == "dp" else "fla"
    valid = source.dropna(subset=[col])
    if valid.empty:
        return None, currently_running, latest
    row = valid.iloc[-1]
    return float(row[col]), currently_running, row


def format_chiller_value(metric: str, value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    if metric == "temp":
        return f"{value:.1f} C"
    if metric == "dp":
        return f"{value:.1f} kPa"
    return f"{value:.0f}%"


def chiller_alert(metric: str, unit: str, state: str) -> tuple[str, str]:
    if state == "missing":
        return "neutral", f"{unit} has no usable reading in this historian window. Indication only."
    if state == "off":
        return "neutral", f"{unit} was off at the end of the window. Last running reading is shown. Indication only."
    if metric == "temp":
        if state == "high":
            return "alert", f"ALERT  {unit} oil temperature above 55 C. Indication only — no root-cause / no auto shutdown."
        return "ok", f"{unit} oil temperature is within the 55 C threshold. Indication only."
    if metric == "dp":
        if state == "low":
            return "alert", f"ALERT  {unit} oil pressure below 160 kPa (possible leak / pump / filter). Indication only."
        if state == "high":
            return "alert", f"ALERT  {unit} oil pressure above 280 kPa. Indication only."
        return "ok", f"{unit} oil pressure is within 160 / 280 kPa. Indication only."
    if state == "high":
        return "alert", f"ALERT  {unit} FLA% above 95% (overcurrent proxy). No raw Amp tag in the export. Indication only."
    if state == "low":
        return "alert", f"ALERT  {unit} FLA% below 40% while running. No raw Amp tag in the export. Indication only."
    return "ok", f"{unit} motor FLA% is within 40 / 95%. Indication only."


def plot_chiller_trend(unit_df: pd.DataFrame, metric: str):
    fig, ax = plt.subplots(figsize=(11.4, 3.7), dpi=135)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    if metric == "temp":
        plot_df = unit_df.dropna(subset=["oil_temp"])
        y = plot_df["oil_temp"]
        ylabel = "Oil temp (C)"
        thresholds = [(55, "threshold (55 C)")]
    elif metric == "dp":
        plot_df = unit_df.loc[chiller_running_mask(unit_df)].dropna(subset=["oil_dp"])
        y = plot_df["oil_dp"]
        ylabel = "Oil pressure (kPa)"
        thresholds = [(160, "low (160 kPa)"), (280, "high (280 kPa)")]
    else:
        plot_df = unit_df.loc[chiller_running_mask(unit_df)].dropna(subset=["fla"])
        y = plot_df["fla"]
        ylabel = "Motor FLA%"
        thresholds = [(40, "low (40%)"), (95, "high (95%)")]
    if not plot_df.empty:
        plot_df = plot_df.sort_values("Timestamp")
        gap = plot_df["Timestamp"].diff() > pd.Timedelta("30min")
        segment = gap.cumsum()
        for _, part in plot_df.groupby(segment):
            ax.plot(
                part["Timestamp"],
                part[y.name],
                color="#1d5f8a",
                lw=2.0,
                marker="o",
                markersize=3.0,
                markevery=max(1, len(part) // 18),
            )
    for level, label in thresholds:
        ax.axhline(level, color="#991b1b", lw=1.4)
        if not plot_df.empty:
            ax.text(
                plot_df["Timestamp"].iloc[0],
                level,
                f"{label}  ",
                color="#991b1b",
                fontsize=9,
                fontweight="bold",
                va="bottom",
                ha="left",
            )
    if not plot_df.empty and metric == "dp":
        ax.set_ylim(min(140.0, float(y.min()) - 8.0), max(300.0, float(y.max()) + 8.0))
    elif not plot_df.empty and metric == "fla":
        ax.set_ylim(0.0, max(110.0, float(y.max()) + 5.0))
    ax.set_ylabel(ylabel, fontsize=10.5, color="#0f172a")
    ax.tick_params(labelsize=9.5)
    ax.grid(True, axis="y", color="#e2e8f0", lw=0.65)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    fig.tight_layout()
    return fig


def related_text(row: pd.Series | None) -> list[tuple[str, str]]:
    if row is None:
        return [
            ("ON / load", "—"),
            ("Running hours", "—"),
            ("CHWS / CHWR", "—"),
            ("CDW in / out", "—"),
            ("Evap / cond P", "—"),
            ("Related only", "ML framework"),
        ]
    fla = row.get("fla")
    running = bool(pd.notna(fla) and float(fla) >= 10)
    load = "—" if pd.isna(fla) else f"{float(fla):.0f}%"
    hours = row.get("running_hours")
    hours_txt = "—" if pd.isna(hours) else f"{float(hours):,.0f} h"
    def pair(a, b, unit):
        if pd.isna(a) or pd.isna(b):
            return "—"
        return f"{float(a):.1f} / {float(b):.1f} {unit}"
    return [
        ("ON / load", f"{'ON' if running else 'OFF'} | {load}"),
        ("Running hours", hours_txt),
        ("CHWS / CHWR", pair(row.get("chw_supply"), row.get("chw_return"), "C")),
        ("CDW in / out", pair(row.get("cdw_supply"), row.get("cdw_return"), "C")),
        ("Evap / cond P", pair(row.get("evap_pressure"), row.get("cond_pressure"), "kPa")),
        ("Related only", "ML framework"),
    ]


def chiller_fleet_snapshot(metric: str) -> list[dict]:
    panel = load_chiller_condition()
    if panel.empty:
        return []
    rows = []
    for unit in dict.fromkeys(panel["unit"].tolist()):
        unit_df = panel.loc[panel["unit"] == unit]
        value, running, _ = chiller_reading(unit_df, metric)
        state = chiller_metric_state(metric, value, running if metric != "temp" else True)
        if metric in {"dp", "fla"} and state == "ok" and not running:
            state = "off"
        rows.append({"unit": unit, "value": value, "state": state})
    return rows


def collect_dashboard_alerts() -> list[dict]:
    alerts = []
    for case in MAKEUP_CASES:
        alerts.append(
            {
                "page": "Makeup Water",
                "item": case["system"],
                "reading": f"{case['peak_lps']:.1f} L/s · {case['duration_min']} min",
                "detail": case["status_sub"],
            }
        )
    labels = {
        "temp": ("Chiller Oil Temp", "above 55 C"),
        "dp": ("Chiller Oil Pressure", "outside 160 / 280 kPa"),
        "fla": ("Chiller Current", "outside 40 / 95% FLA"),
    }
    for metric, (page, rule) in labels.items():
        for row in chiller_fleet_snapshot(metric):
            if row["state"] not in {"high", "low"}:
                continue
            alerts.append(
                {
                    "page": page,
                    "item": row["unit"],
                    "reading": format_chiller_value(metric, row["value"]),
                    "detail": rule,
                }
            )
    return alerts


ALERT_TOPICS = [
    "Makeup Water",
    "Chiller Oil Temp",
    "Chiller Oil Pressure",
    "Chiller Current",
]


def topic_alert_summary(topic: str) -> tuple[str, str]:
    alerts = [alert for alert in collect_dashboard_alerts() if alert["page"] == topic]
    if not alerts:
        return "No active alert", "This topic is within its indication limits."
    if topic == "Makeup Water":
        latest = alerts[0]
        return (
            f"{len(alerts)} abnormal cases",
            f"{latest['item']}: {latest['detail']}.",
        )
    worst = alerts[0]
    if topic == "Chiller Oil Temp":
        worst = max(alerts, key=lambda alert: float(alert["reading"].split()[0]))
        return (
            f"{len(alerts)} units above 55 C",
            f"Highest: {worst['item']} at {worst['reading']}.",
        )
    return (
        f"{len(alerts)} units outside limit",
        f"{worst['item']}: {worst['reading']} · {worst['detail']}.",
    )


@st.dialog("Alert", width="small")
def render_alert_modal() -> None:
    idx = int(st.session_state.get("alert_topic_idx", 0))
    idx = max(0, min(idx, len(ALERT_TOPICS) - 1))
    topic = ALERT_TOPICS[idx]
    headline, detail = topic_alert_summary(topic)
    st.markdown(f"**{topic}**")
    st.markdown(
        f'<div class="status-banner-alert"><b>{headline}</b><br>{detail}</div>'
        if headline != "No active alert"
        else f'<div class="status-banner-ok"><b>{headline}</b><br>{detail}</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Topic {idx + 1} of {len(ALERT_TOPICS)}")
    prev_col, next_col = st.columns(2)
    if prev_col.button("Previous", disabled=idx == 0, use_container_width=True):
        st.session_state.alert_topic_idx = idx - 1
        st.session_state.show_alert_modal = True
        st.rerun()
    next_label = "Close" if idx == len(ALERT_TOPICS) - 1 else "Next"
    if next_col.button(next_label, use_container_width=True):
        if idx < len(ALERT_TOPICS) - 1:
            st.session_state.alert_topic_idx = idx + 1
            st.session_state.show_alert_modal = True
        st.rerun()
    if st.button("Disable alerts", use_container_width=True):
        st.session_state.alerts_enabled = False
        st.session_state.alert_topic_idx = 0
        st.rerun()


def render_chiller_condition_page(page_name: str) -> None:
    metric = CHILLER_PAGES[page_name]
    panel = load_chiller_condition()
    if panel.empty:
        st.error("Chiller condition data is missing: artifacts/pm/chiller_condition/dashboard_units.parquet")
        return

    units = list(dict.fromkeys(panel["unit"].tolist()))
    window = f"{panel['Timestamp'].min():%Y-%m-%d %H:%M} – {panel['Timestamp'].max():%Y-%m-%d %H:%M}"
    titles = {
        "temp": ("Current Oil temp", "55 C", "55", "Oil temp", "Oil temp trend"),
        "dp": ("Current Oil pressure", "Low 160 / High 280 kPa", "160 / 280", "Oil pressure", "Oil pressure trend"),
        "fla": ("Current Motor FLA", "Low 40% / High 95% FLA", "40 / 95", "Motor FLA", "Motor FLA trend"),
    }
    current_label, threshold_value, threshold_cell, value_header, trend_title = titles[metric]
    threshold_sub = "historian oil-pressure band" if metric == "dp" else "indication threshold"

    readings = {}
    states = {}
    rows_by_unit = {}
    for unit in units:
        unit_df = panel.loc[panel["unit"] == unit]
        value, running, row = chiller_reading(unit_df, metric)
        state = chiller_metric_state(metric, value, running if metric != "temp" else True)
        if metric in {"dp", "fla"} and state == "ok" and not running:
            state = "off"
        readings[unit] = value
        states[unit] = state
        rows_by_unit[unit] = row

    select_key = f"chiller_{metric}"
    abnormal_units = [unit for unit in units if states[unit] in {"high", "low"}]
    if st.session_state.get(select_key) not in units:
        st.session_state[select_key] = abnormal_units[0] if abnormal_units else units[0]

    st.markdown(
        f'<div class="top-header"><div class="title">{page_name}</div>'
        f'<div class="meta">Historian export &nbsp;&nbsp;|&nbsp;&nbsp; Window: {window}</div></div>',
        unsafe_allow_html=True,
    )
    selected = st.selectbox("Selected chiller", units, key=select_key)
    value = readings[selected]
    state = states[selected]
    tone, alert = chiller_alert(metric, selected, state)
    covered = sum(readings[unit] is not None for unit in units)

    k1, k2, k3, k4 = st.columns(4, gap="small")
    render_kpi(k1, current_label, format_chiller_value(metric, value), "selected machine", "blue")
    render_kpi(k2, "Alert threshold", threshold_value, threshold_sub, "amber")
    render_kpi(k3, "Fleet abnormal", f"{len(abnormal_units)} units", "threshold indication only", "red")
    render_kpi(k4, "Covered machines", f"{covered} / {len(units)}", "compressor units in this export", "green")

    banner = {"alert": "status-banner-alert", "ok": "status-banner-ok"}.get(tone, "status-banner-neutral")
    st.markdown(f'<div class="{banner}">{alert}</div>', unsafe_allow_html=True)

    latest_row = panel.loc[panel["unit"] == selected].iloc[-1]
    rel_rows = "".join(
        f"<tr><td>{name}</td><td>{val}</td></tr>" for name, val in related_text(latest_row)
    )
    related_table = (
        '<table class="ppt-table ppt-table-lg">'
        "<thead><tr><th>Param</th><th>Value</th></tr></thead>"
        f"<tbody>{rel_rows}</tbody></table>"
    )
    flag_html = {
        "high": "<span class='flag-abnormal'>Abnormal</span>",
        "low": "<span class='flag-abnormal'>Abnormal</span>",
        "ok": "<span class='flag-normal'>Normal</span>",
        "off": "<span class='flag-off'>Off</span>",
        "missing": "<span class='flag-off'>No sample</span>",
    }
    trs = []
    for unit in units:
        bg = ' style="background:#eff6ff;"' if unit == selected else ""
        shown = format_chiller_value(metric, readings[unit]).replace(" C", "").replace(" kPa", "").replace("%", "")
        trs.append(
            f"<tr{bg}><td>{unit}</td><td class='num'>{shown}</td>"
            f"<td class='num'>{threshold_cell}</td><td>{flag_html[states[unit]]}</td></tr>"
        )
    fleet_table = (
        '<div style="overflow-x:auto; max-height: 420px; overflow-y: auto;">'
        '<table class="ppt-table ppt-table-lg">'
        f"<thead><tr><th>Machine</th><th class='num'>{value_header}</th>"
        "<th class='num'>Threshold</th><th>Flag</th></tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div>"
    )

    def render_related_card() -> None:
        with st.container(border=True):
            st.markdown('<div class="card-title">Related parameters</div>', unsafe_allow_html=True)
            st.markdown(related_table, unsafe_allow_html=True)

    def render_fleet_card() -> None:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Fleet status (threshold indication)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(fleet_table, unsafe_allow_html=True)

    if metric == "fla":
        fleet_col, rel_col = st.columns([1.55, 0.85], gap="small")
        with fleet_col:
            render_fleet_card()
        with rel_col:
            render_related_card()
    else:
        left, right = st.columns([1.7, 0.82], gap="small")
        with left:
            with st.container(border=True):
                st.markdown(
                    f'<div class="card-title">{trend_title} | selected machine</div>',
                    unsafe_allow_html=True,
                )
                fig = plot_chiller_trend(panel.loc[panel["unit"] == selected], metric)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
        with right:
            render_related_card()
        render_fleet_card()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">KTDCS</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">Risk Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section">PAGES</div>', unsafe_allow_html=True)
    query_page = PAGE_QUERY.get(st.query_params.get("page"))
    if "dash_page" not in st.session_state and query_page:
        st.session_state.dash_page = query_page
    dash_page = st.radio(
        "Page",
        ["P1 Peak Capacity", "Makeup Water", "Chiller Oil Temp", "Chiller Oil Pressure", "Chiller Current"],
        key="dash_page",
        label_visibility="collapsed",
    )
    st.markdown("<div style='height: 18vh'></div>", unsafe_allow_html=True)
    if "alerts_enabled" not in st.session_state:
        st.session_state.alerts_enabled = False
    alert_count = len(collect_dashboard_alerts())
    alert_label = "View alerts" if st.session_state.alerts_enabled else "Enable alerts"
    if st.button(alert_label, key="nav_alert_button", use_container_width=True):
        st.session_state.alerts_enabled = True
        st.session_state.alert_topic_idx = 0
        st.session_state.show_alert_modal = True
    note = (
        f"Alerts on · {alert_count} active"
        if st.session_state.alerts_enabled
        else "Alerts off"
    )
    st.markdown(f'<div class="sidebar-alert-note">{note}</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:0.72rem;color:#64748b;">Local Streamlit | NP MPC Live</div>', unsafe_allow_html=True)

if st.session_state.get("show_alert_modal"):
    st.session_state.show_alert_modal = False
    render_alert_modal()

if dash_page == "Makeup Water":
    render_makeup_page()
    st.stop()
if dash_page in CHILLER_PAGES:
    render_chiller_condition_page(dash_page)
    st.stop()


# ---------------------------------------------------------------------------
# Defaults & State
# ---------------------------------------------------------------------------
SCENARIOS = [
    "2027 HKO Forecast — P50 (Normal)",
    "2027 HKO Forecast — P90 (Hot Year)",
    "2026 Measured Baseline",
]
if "p1_scenario" not in st.session_state:
    st.session_state.p1_scenario = SCENARIOS[0] if FORECAST_2027_CSV.exists() else SCENARIOS[2]

base_df = load_scenario_df(st.session_state.p1_scenario)
default_peak_kwr = round(float(base_df["peak_q_MW"].max()) * 1000.0, 0)
default_uplift = 0.0 if st.session_state.p1_scenario.startswith("2027 HKO") else 5.0

defaults = {
    "p1_peak_thresh": 92.0,
    "p1_min_cap": 28.0,
    "p1_flow_thresh": 2361.0,
    "p1_pred_cool": default_peak_kwr,
    "p1_demand_pct": default_uplift,
    "p1_future_cap": 92.0,
    "p1_sw_limit": 1250.0,
}
had_old_sw = "p1_sw_limit" in st.session_state
had_old_flow = "p1_flow_thresh" in st.session_state
already_lps = st.session_state.get("p1_flow_unit") == "lps"
# Older sessions stored the annual peak as the +5% design peak.
old_pred = st.session_state.get("p1_pred_cool") if "p1_demand_pct" not in st.session_state else None
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v
if old_pred is not None:
    st.session_state.p1_pred_cool = round(float(old_pred) / 1.05, 0)
if "p1_month_mw" not in st.session_state:
    st.session_state.p1_month_mw = {}
# Older sessions stored these two limits in m3/h. Convert those values once.
if not already_lps:
    if had_old_sw:
        st.session_state.p1_sw_limit = round(float(st.session_state.p1_sw_limit) / 3.6, 1)
    if had_old_flow:
        st.session_state.p1_flow_thresh = round(float(st.session_state.p1_flow_thresh) / 3.6, 1)
    st.session_state.p1_flow_unit = "lps"

chillers_list = [
    ("1-1", "WCC-N-1-1 chiller", True),
    ("1-2", "WCC-N-1-2 chiller", True),
    ("1-3", "WCC-N-1-3 chiller", True),
    ("1-4", "WCC-N-1-4 chiller", True),
    ("2-1", "WCC-N-2-1 chiller", True),
    ("2-2", "WCC-N-2-2 chiller", True),
    ("2-3", "WCC-N-2-3 chiller (NIS)", False),
    ("2-4", "WCC-N-2-4 chiller", True),
    ("2-5", "WCC-N-2-5 chiller", True),
    ("2-6", "WCC-N-2-6 chiller", True),
    ("2-7", "WCC-N-2-7 chiller", True),
    ("2-8", "WCC-N-2-8 chiller (NIS)", False),
]
pumps_list = [
    ("CHPP-N-1-1 CHW pump", True),
    ("CHPP-N-2-1 CHW pump", True),
    ("CHPP-N-2-4 CHW pump", False),
    ("CP-N-1-1 CDW pump", True),
    ("CP-N-2-1 CDW pump", True),
    ("CP-N-2-3 CDW pump", True),
    ("CP-N-2-8 CDW pump", True),
    ("... other pumps ON", True),
]

avail_chillers = {
    cid
    for i, (cid, _, default) in enumerate(chillers_list)
    if st.session_state.get(f"chk_c_{i}", default)
}
avail_pumps = sum(
    st.session_state.get(f"chk_p_{i}", default) for i, (_, default) in enumerate(pumps_list)
)
if st.session_state.get("chk_p_7", True):
    avail_pumps += 4
avail_total = len(avail_chillers) + avail_pumps

# ---------------------------------------------------------------------------
# Run Real NP MPC
# ---------------------------------------------------------------------------
picker = load_mpc_picker()
mpc_rows = run_monthly_mpc(
    picker,
    base_df,
    avail_chillers,
    st.session_state.p1_pred_cool,
    sw_limit_lps=st.session_state.p1_sw_limit,
    demand_pct=st.session_state.p1_demand_pct,
    month_override_mw=st.session_state.p1_month_mw,
)
peak_row = max(mpc_rows, key=lambda r: r["q_kw"])
peak_machines = peak_row["n_ch"] * 3
feasible = [r for r in mpc_rows if r["n_ch"] > 0]
peak_sw_lps = max((r["sw_lps"] for r in feasible), default=0.0)
sw_ok = len(feasible) == len(mpc_rows) and peak_sw_lps <= st.session_state.p1_sw_limit
infeasible_months = [r["Month"] for r in mpc_rows if r["n_ch"] == 0]

# ---------------------------------------------------------------------------
# Header & 4 KPI Cards
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="top-header"><div class="title">P1 Peak Capacity</div>'
    f'<div class="meta">Scenario: {st.session_state.p1_scenario} &nbsp;&nbsp;|&nbsp;&nbsp; Horizon: 12 months</div></div>',
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4, gap="small")
render_kpi(
    k1,
    "Next-12m peak (pred.)",
    f"{max(r['design_mw'] for r in mpc_rows):.1f} MW",
    f"{st.session_state.p1_pred_cool/1000:.2f} MW {'HKO model' if st.session_state.p1_scenario.startswith('2027 HKO') else 'measured'} + {st.session_state.p1_demand_pct:.1f}%",
            "red" if max(r["design_mw"] for r in mpc_rows) > st.session_state.p1_peak_thresh else "amber",
)
render_kpi(
    k2,
    "Occupancy (peak month)",
    f"{peak_machines} / 24 machines" if peak_row["n_ch"] > 0 else "Infeasible",
    f"{peak_row['n_ch']} chillers in {peak_row['Month']} (NP MPC)"
    if not infeasible_months
    else f"Infeasible: {', '.join(infeasible_months)}",
    "blue" if not infeasible_months else "red",
)
render_kpi(
    k3,
    "Availability",
    f"{avail_total} / 24 available",
    f"{len(avail_chillers)} chillers + {avail_pumps} pumps",
    "green",
)
render_kpi(
    k4,
    "SW flow at peak",
    f"{peak_sw_lps:,.0f} L/s" if sw_ok else "Need check",
    (
        f"Within limit {st.session_state.p1_sw_limit:,.0f} L/s"
        if sw_ok
        else (
            f"No combo under SW limit {st.session_state.p1_sw_limit:,.0f} L/s"
            if infeasible_months
            else f"Within limit {st.session_state.p1_sw_limit:,.0f} L/s"
        )
    ),
    "green" if sw_ok else "amber",
)

st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main 2-Column Body
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.72, 1.0], gap="medium")

with left_col:
    hourly_2026 = load_hourly_2026()
    month_labels = [r["Month"] for r in mpc_rows]
    default_zoom_idx = month_labels.index(peak_row["Month"]) if peak_row["Month"] in month_labels else 0

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Month Zoom-In | Peak Hour, Flow & MPC Combination</div>',
            unsafe_allow_html=True,
        )
        s1, s2 = st.columns([1.0, 2.0], gap="small")
        sel_month = s1.selectbox(
            "Select month",
            month_labels,
            index=default_zoom_idx,
            label_visibility="collapsed",
        )
        zoom_mode = s2.radio(
            "Zoom view",
            ["Peak Day (24h)", "Full Month"],
            horizontal=True,
            label_visibility="collapsed",
        )

        sel_row = next(r for r in mpc_rows if r["Month"] == sel_month)
        is_hko_27 = st.session_state.p1_scenario.startswith("2027 HKO")
        base_word = "HKO model" if is_hko_27 else "Measured"
        demand_note = (
            "Manual peak"
            if sel_row["manual"]
            else f"{base_word} {sel_row['peak_mw']:.2f} MW + {st.session_state.p1_demand_pct:.1f}%"
        )
        ed1, ed2, ed3 = st.columns([1.4, 0.8, 0.8], gap="small")
        peak_key = f"month_peak_in_{sel_month}"
        if peak_key not in st.session_state:
            st.session_state[peak_key] = float(
                st.session_state.p1_month_mw.get(sel_month, sel_row["auto_mw"])
            )
        month_peak_in = ed1.number_input(
            f"{sel_month} peak demand (MW)",
            min_value=0.0,
            step=0.5,
            key=peak_key,
        )
        ed2.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        if ed2.button("Set month", use_container_width=True):
            st.session_state.p1_month_mw[sel_month] = float(month_peak_in)
            st.rerun()
        ed3.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
        if ed3.button("Clear month", use_container_width=True):
            st.session_state.p1_month_mw.pop(sel_month, None)
            st.session_state.pop(f"month_peak_in_{sel_month}", None)
            st.rerun()
        z_combo = sel_row["combo_short"] if sel_row["n_ch"] else "Infeasible"
        z_combo_sub = (
            f"{sel_row['n_ch']} chillers | cap {sel_row['cap_mw']:.1f} MW"
            if sel_row["n_ch"]
            else "Exceeds SW limit or availability"
        )
        wx_sub = (
            f"Tmax {sel_row['wx_tmax']:.1f}°C | RH {sel_row['wx_rh']:.0f}% | Twb {sel_row['wx_twb']:.1f}°C"
            if pd.notna(sel_row.get("wx_tmax"))
            else "Monthly peak hour (local time)"
        )
        z_combo_cls = "kpi-blue" if sel_row["n_ch"] else "kpi-red"
        st.markdown(
            f"""
            <div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0.5rem;margin:0.25rem 0 0.55rem 0;">
                <div class="kpi-card kpi-amber" style="height:auto;min-width:0;padding:0.5rem 0.75rem;">
                    <div class="kpi-label">{sel_month} Predicted Peak Demand</div>
                    <div class="kpi-value" style="font-size:1.05rem;">{sel_row['design_mw']:.2f} MW</div>
                    <div class="kpi-sub">{demand_note}</div>
                </div>
                <div class="kpi-card kpi-blue" style="height:auto;min-width:0;padding:0.5rem 0.75rem;">
                    <div class="kpi-label">Predicted Peak Hour & HKO Weather</div>
                    <div class="kpi-value" style="font-size:1.05rem;">{sel_row['Peak Time']}</div>
                    <div class="kpi-sub">{wx_sub}</div>
                </div>
                <div class="kpi-card kpi-green" style="height:auto;min-width:0;padding:0.5rem 0.75rem;">
                    <div class="kpi-label">Peak Flow (CHW / Condenser)</div>
                    <div class="kpi-value" style="font-size:1.05rem;">{int(round(sel_row['chw_lps'])):,} L/s CHW</div>
                    <div class="kpi-sub">SWP {int(round(sel_row['sw_lps'])):,} L/s | CP/CT {int(round(sel_row['cp_lps'])):,} L/s</div>
                </div>
                <div class="kpi-card {z_combo_cls}" style="height:auto;min-width:0;padding:0.5rem 0.75rem;">
                    <div class="kpi-label">Predicted MPC Combination</div>
                    <div class="kpi-value" style="font-size:0.98rem;">{z_combo}</div>
                    <div class="kpi-sub">{z_combo_sub}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        fig_zoom = plot_month_zoom(hourly_2026, sel_row, view_mode=zoom_mode)
        st.pyplot(fig_zoom, use_container_width=True)
        plt.close(fig_zoom)

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">NP monthly peak, current MPC (table-median power)</div>',
            unsafe_allow_html=True,
        )
        fig1 = plot_peak_capacity_mpc(
            mpc_rows,
            threshold_mw=st.session_state.p1_peak_thresh,
            selected_month=sel_month,
            is_forecast=st.session_state.p1_scenario.startswith("2027 HKO"),
            demand_pct=st.session_state.p1_demand_pct,
        )
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Condenser flow from the machines in the MPC combo</div>',
            unsafe_allow_html=True,
        )
        fig3 = plot_condenser_flow_mpc(mpc_rows, sw_limit_lps=st.session_state.p1_sw_limit)
        st.pyplot(fig3, use_container_width=True)
        plt.close(fig3)

    with st.container(border=True):
        st.markdown(
            '<div class="card-title">Predicted monthly peak time, demand & flow</div>',
            unsafe_allow_html=True,
        )
        st.markdown(render_peak_summary_table(mpc_rows), unsafe_allow_html=True)

with right_col:
    with st.container(border=True):
        st.markdown('<div class="blue-panel-header">User inputs | threshold & available machines</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-hint">'
            "Choose a 2027 HKO forecast scenario or adjust thresholds/machines, then click Apply. "
            "All flow values are L/s. Seawater flow limit is a hard MPC constraint."
            "</div>",
            unsafe_allow_html=True,
        )

        chosen_scenario = st.selectbox(
            "Forecast scenario (Official HKO SE1 + HKO RH)",
            SCENARIOS,
            index=SCENARIOS.index(st.session_state.p1_scenario),
        )
        if chosen_scenario != st.session_state.p1_scenario:
            st.session_state.p1_scenario = chosen_scenario
            new_df = load_scenario_df(chosen_scenario)
            st.session_state.p1_pred_cool = round(float(new_df["peak_q_MW"].max()) * 1000.0, 0)
            st.session_state.p1_demand_pct = 0.0 if chosen_scenario.startswith("2027 HKO") else 5.0
            st.session_state.p1_month_mw = {}
            for label in new_df["label"].tolist():
                st.session_state.pop(f"month_peak_in_{label}", None)
            st.rerun()

        u1, u2 = st.columns(2, gap="small")
        with u1:
            peak_thresh = st.number_input("Peak capacity threshold (MW)", value=float(st.session_state.p1_peak_thresh), step=1.0)
            flow_thresh = st.number_input("Flowrate threshold (L/s)", value=float(st.session_state.p1_flow_thresh), step=50.0)
            future_cap = st.number_input("Future plant capacity (MW)", value=float(st.session_state.p1_future_cap), step=1.0)
        with u2:
            min_cap = st.number_input("Min operation capacity (MW)", value=float(st.session_state.p1_min_cap), step=1.0)
            pred_cool = st.number_input("Annual measured peak (kWr)", value=float(st.session_state.p1_pred_cool), step=1000.0)
            demand_pct = st.number_input("Demand uplift (%)", value=float(st.session_state.p1_demand_pct), step=1.0)
            sw_limit = st.number_input("Seawater flow limit (L/s)", value=float(st.session_state.p1_sw_limit), step=50.0)

        st.markdown(
            "<div style='font-size:0.80rem;font-weight:600;color:#0f172a;margin:0.55rem 0 0.2rem 0;'>"
            "Available machines (tick = available for occupancy)</div>",
            unsafe_allow_html=True,
        )
        mc1, mc2 = st.columns(2, gap="small")
        with mc1:
            for i, (_, name, default) in enumerate(chillers_list):
                st.checkbox(name, value=st.session_state.get(f"chk_c_{i}", default), key=f"chk_c_{i}")
        with mc2:
            for i, (name, default) in enumerate(pumps_list):
                st.checkbox(name, value=st.session_state.get(f"chk_p_{i}", default), key=f"chk_p_{i}")

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        b1, b2, b3 = st.columns(3, gap="small")
        if b1.button("Apply", type="primary", use_container_width=True):
            st.session_state.p1_peak_thresh = peak_thresh
            st.session_state.p1_min_cap = min_cap
            st.session_state.p1_flow_thresh = flow_thresh
            st.session_state.p1_pred_cool = pred_cool
            st.session_state.p1_demand_pct = demand_pct
            st.session_state.p1_future_cap = future_cap
            st.session_state.p1_sw_limit = sw_limit
            st.rerun()
        b2.button("Load file", use_container_width=True)
        if b3.button("Reset", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v
            for i, (_, _, default) in enumerate(chillers_list):
                st.session_state[f"chk_c_{i}"] = default
            for i, (_, default) in enumerate(pumps_list):
                st.session_state[f"chk_p_{i}"] = default
            st.session_state.p1_month_mw = {}
            for label in base_df["label"].tolist():
                st.session_state.pop(f"month_peak_in_{label}", None)
            st.rerun()
