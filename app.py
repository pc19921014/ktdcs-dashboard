"""KTDCS risk dashboards.

Page tabs switch the view. Charts are the source images, and the
cards, tables, and inputs are a static layout matching those screens.
"""

import csv
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
CHILLER_REF = ROOT / "data" / "chiller_target_cost.csv"
FALLBACK_CHILLERS = [
    "WCC-N-1-1",
    "WCC-N-1-2",
    "WCC-N-1-3",
    "WCC-N-1-4",
    "WCC-N-2-1",
    "WCC-N-2-2",
    "WCC-N-2-3",
    "WCC-N-2-4",
    "WCC-N-2-5",
    "WCC-N-2-6",
    "WCC-N-2-7",
    "WCC-N-2-8",
    "WCC-S-1-1",
    "WCC-S-1-2",
    "WCC-S-1-3",
    "WCC-S-1-4",
    "WCC-S-1-5",
    "WCC-S-2-2",
    "WCC-S-2-3",
    "WCC-S-3-2",
    "WCC-S-3-3",
    "WCC-S-3-4",
    "WCC-S-3-5",
]

PAGES = [
    ("peak", "P1 Peak Capacity"),
    ("makeup", "Makeup Water"),
    ("oil_temp", "Chiller Oil Temp"),
    ("oil_press", "Chiller Oil Pressure"),
    ("current", "Chiller Current"),
]

RELATED = [
    ["ON / load", "ON | 72%"],
    ["Running hours", "18,420 h"],
    ["CHWS / CHWR", "6.8 / 12.1 C"],
    ["CDW in / out", "29.4 / 34.1 C"],
    ["Evap / cond P", "42 / 88 kPa"],
    ["Related only", "ML framework"],
]


def html(fragment: str) -> None:
    st.markdown(fragment, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str, tone: str) -> str:
    size = "v long" if len(value) > 18 else "v"
    return (
        f'<div class="kpi {tone}">'
        f'<div class="k">{label}</div>'
        f'<div class="{size}">{value}</div>'
        f'<div class="s">{sub}</div>'
        f"</div>"
    )


def kpis(items: list[tuple[str, str, str, str]]) -> str:
    return '<div class="kpis">' + "".join(kpi(*item) for item in items) + "</div>"


def flag(bad: bool = False) -> str:
    if bad:
        return '<span class="bad">Abnormal</span>'
    return '<span class="ok">Normal</span>'


def table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{cell}</th>" for cell in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="card"><div class="card-title">{title}</div>'
        f'<table class="grid"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def field(label: str, value: str, unit: str) -> str:
    return (
        f'<div class="field"><div class="lbl">{label}</div>'
        f'<div class="box"><span>{value}</span><em>{unit}</em></div></div>'
    )


def tick(label: str, on: bool = True) -> str:
    state = "on" if on else "off"
    mark = "✓" if on else ""
    return f'<div class="tick"><i class="{state}">{mark}</i><span>{label}</span></div>'


def header(title: str, meta: str) -> None:
    html(
        f'<div class="topbar"><div class="title">{title}</div>'
        f'<div class="meta">{meta}</div></div>'
    )


def chart(name: str) -> None:
    st.image(str(ASSETS / name), width="stretch")


def sidebar(active: str) -> None:
    html(
        '<div class="brand"><div class="logo">KTDCS</div>'
        '<div class="sub">Risk Management</div></div>'
        '<div class="nav-label">PAGES</div>'
    )
    for page_id, label in PAGES:
        st.button(
            label,
            key=f"nav_{page_id}",
            type="primary" if page_id == active else "secondary",
            width="stretch",
            on_click=select_page,
            args=(page_id,),
        )
    html('<div class="side-foot">Local Streamlit | monthly / 10-min</div>')


def render_peak() -> None:
    header("P1 Peak Capacity", "Refresh: monthly &nbsp;&nbsp; Horizon: 12 months")
    html(
        kpis(
            [
                ("Next-12m peak (pred.)", "86.4 MW", "vs plant cap 92.0 MW", "amber"),
                (
                    "Occupancy (peak month)",
                    "18 / 24 machines",
                    "from available-machine input",
                    "blue",
                ),
                (
                    "Availability",
                    "22 / 24 available",
                    "user-set NIS / maintenance",
                    "green",
                ),
                (
                    "SW flow at peak",
                    "Need check",
                    "vs flowrate threshold input",
                    "amber",
                ),
            ]
        )
    )
    left, right = st.columns([1.62, 1], gap="small")
    with left:
        chart("peak.png")
        html(
            table(
                "Monthly operating machine list (uses available-machine input)",
                ["Month", "Chillers ON", "Pumps ON", "Peak kWr"],
                [
                    ["Jun", "WCC-N-2-3/5/6/7", "CHPP 6 | CP 6", "81,200"],
                    ["Jul", "WCC-N-2-3/5/6/7/8", "CHPP 7 | CP 7", "86,400"],
                    ["Aug", "WCC-N-2-3/5/6/7", "CHPP 6 | CP 6", "83,100"],
                    ["Sep", "WCC-N-1-3 + N-2-3/5", "CHPP 5 | CP 5", "72,400"],
                    ["Oct", "WCC-N-1-3 + N-2-3", "CHPP 4 | CP 4", "64,800"],
                ],
            )
        )
    with right:
        chillers = [
            ("WCC-N-1-1 chiller", True),
            ("WCC-N-1-2 chiller", True),
            ("WCC-N-1-3 chiller", True),
            ("WCC-N-1-4 chiller", True),
            ("WCC-N-2-1 chiller", True),
            ("WCC-N-2-2 chiller", True),
            ("WCC-N-2-3 chiller", True),
            ("WCC-N-2-4 chiller", False),
            ("WCC-N-2-5 chiller", True),
            ("WCC-N-2-6 chiller", True),
            ("WCC-N-2-7 chiller", True),
            ("WCC-N-2-8 chiller", True),
        ]
        pumps = [
            ("CHPP-N-1-1 CHW pump", True),
            ("CHPP-N-2-1 CHW pump", True),
            ("CHPP-N-2-4 CHW pump", False),
            ("CP-N-1-1 CDW pump", True),
            ("CP-N-2-1 CDW pump", True),
            ("CP-N-2-3 CDW pump", True),
            ("CP-N-2-8 CDW pump", True),
            ("... other pumps ON", True),
        ]
        html(
            '<div class="panel">'
            '<div class="panel-h">User inputs | threshold &amp; available machines</div>'
            '<div class="panel-b">'
            '<p class="hint">Type values below, or load from manual file.</p>'
            '<div class="fields">'
            + field("Peak capacity threshold", "92.0", "MW")
            + field("Min operation capacity", "28.0", "MW")
            + field("Flowrate threshold", "4,500", "m3/h")
            + field("Predicted cooling (peak)", "86,400", "kWr")
            + field("Future plant capacity", "92.0", "MW")
            + field("Seawater flow limit", "3,800", "m3/h")
            + "</div>"
            '<div class="subhead">Available machines <span>(tick = available for occupancy)</span></div>'
            '<div class="check-grid"><div>'
            + "".join(tick(label, on) for label, on in chillers)
            + "</div><div>"
            + "".join(tick(label, on) for label, on in pumps)
            + "</div></div>"
            '<div class="actions">'
            '<span class="btn primary">Apply</span>'
            '<span class="btn dark">Load file</span>'
            '<span class="btn ghost">Reset</span>'
            "</div></div></div>"
        )


def render_makeup() -> None:
    header("Makeup Water", "Refresh: 10 min &nbsp;&nbsp; Window: past 24 hours")
    html(
        kpis(
            [
                ("NP CHW makeup (now)", "1.8 m3/h", "FET_N_1_FM_01_FR", "blue"),
                ("SP CHW makeup (now)", "2.1 m3/h", "FET_SP_1_5_FM_01_FR", "blue"),
                ("24h max (NP)", "4.6 m3/h", "below threshold 6.0", "green"),
                ("Status", "NORMAL", "threshold-based indication only", "green"),
            ]
        )
    )
    html(
        '<div class="banner ok">No abnormal makeup flow in the last 24 hours. '
        "Threshold: 1 value per tower (from Veolia file).</div>"
    )
    chart("makeup.png")
    left, right = st.columns([1.55, 1], gap="small")
    with left:
        html(
            table(
                "Per-tower / per-system indication",
                ["System", "Tag", "Now", "24h max", "Threshold", "Flag"],
                [
                    ["NP CHW FET", "FET_N_1_FM_01_FR", "1.8", "4.6", "6.0", flag()],
                    ["SP CHW FET", "FET_SP_1_5_FM_01_FR", "2.1", "3.4", "6.0", flag()],
                    ["NP CDW MUT (ref.)", "MUT_N_1_3_FM_01_FR", "0.4", "0.9", "-", flag()],
                ],
            )
        )
    with right:
        html(
            table(
                "Related inputs (ML framework)",
                ["Related param", "Use"],
                [
                    ["CHW main flow", "Load context"],
                    ["CHW pressure / dP", "Seepage context"],
                    ["CHWS / CHWR temp", "Operating regime"],
                    ["Outdoor T / RH", "Ambient"],
                ],
            )
        )


def load_chiller_ids() -> list[str]:
    ids: list[str] = []
    if CHILLER_REF.is_file():
        with CHILLER_REF.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                name = (row.get("machine") or "").strip()
                if name:
                    ids.append(name)
    return ids or list(FALLBACK_CHILLERS)


def format_reading(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric == "temp":
        return f"{value:.1f} C"
    if metric == "dp":
        return f"{value:.1f} kPa"
    return f"{value:.0f} %"


def table_reading(metric: str, value: float | None) -> str:
    if value is None:
        return "—"
    if metric == "fla":
        return f"{value:.0f}%"
    return f"{value:.1f}"


def reading_state(metric: str, value: float | None) -> str:
    if value is None:
        return "missing"
    if metric == "temp":
        return "high" if value > 55 else "ok"
    if metric == "dp":
        if value < 12:
            return "low"
        if value > 25:
            return "high"
        return "ok"
    if value < 40:
        return "low"
    if value > 95:
        return "high"
    return "ok"


def alert_for(metric: str, name: str, state: str) -> tuple[str, str]:
    if state == "missing":
        return (
            "neutral",
            f"{name} is in the chiller reference list and has no sample reading. "
            "Indication only.",
        )
    if metric == "temp":
        if state == "high":
            return (
                "bad",
                f"ALERT &nbsp; {name} oil temperature above threshold. "
                "Indication only — no root-cause / no auto shutdown.",
            )
        return (
            "ok",
            f"{name} oil temperature is within the 55 C threshold. Indication only.",
        )
    if metric == "dp":
        if state == "low":
            return (
                "bad",
                f"ALERT &nbsp; {name} oil differential pressure below low threshold "
                "(possible leak / pump / filter). Indication only.",
            )
        if state == "high":
            return (
                "bad",
                f"ALERT &nbsp; {name} oil differential pressure above high threshold. "
                "Indication only.",
            )
        return (
            "ok",
            f"{name} oil differential pressure is within 12 / 25 kPa. Indication only.",
        )
    if state == "high":
        return (
            "bad",
            f"ALERT &nbsp; {name} FLA% above high threshold (overcurrent proxy). "
            "No raw Amp tag in ExportTags. Indication only.",
        )
    if state == "low":
        return (
            "bad",
            f"ALERT &nbsp; {name} FLA% below low threshold. "
            "No raw Amp tag in ExportTags. Indication only.",
        )
    return ("ok", f"{name} motor FLA% is within 40 / 95%. Indication only.")


def render_machine(
    title: str,
    select_key: str,
    default: str,
    metric: str,
    current_label: str,
    threshold_value: str,
    threshold_cell: str,
    image: str,
    value_header: str,
    samples: dict[str, float],
) -> None:
    names = load_chiller_ids()
    if st.session_state.get(select_key) not in names:
        st.session_state[select_key] = default
    header(title, "Refresh: monthly &nbsp;&nbsp; Window: past 1 month")
    selected = st.selectbox("Selected chiller", names, key=select_key, width=420)
    value = samples.get(selected)
    state = reading_state(metric, value)
    tone, alert = alert_for(metric, selected, state)
    abnormal = sum(
        reading_state(metric, samples.get(name)) == "high"
        or reading_state(metric, samples.get(name)) == "low"
        for name in names
    )
    html(
        kpis(
            [
                (current_label, format_reading(metric, value), "selected machine", "blue"),
                ("Alert threshold", threshold_value, "from Veolia file", "amber"),
                ("Fleet abnormal", f"{abnormal} units", "threshold indication only", "red"),
                (
                    "Covered machines",
                    f"{len(names)} / 40",
                    "chiller reference file",
                    "gray",
                ),
            ]
        )
    )
    html(f'<div class="banner {tone}">{alert}</div>')
    left, right = st.columns([1.7, 0.82], gap="small")
    with left:
        chart(image)
    with right:
        html(table("Related parameters", ["Param", "Value"], RELATED))
    rows = []
    for name in names:
        reading = samples.get(name)
        label = f'<span class="picked">{name}</span>' if name == selected else name
        state = reading_state(metric, reading)
        if state == "missing":
            status = '<span class="na">No sample</span>'
        else:
            status = flag(state != "ok")
        rows.append(
            [
                label,
                table_reading(metric, reading),
                threshold_cell,
                status,
            ]
        )
    html(
        '<div class="pad">'
        + table(
            "Fleet status (threshold indication)",
            ["Machine", value_header, "Threshold", "Flag"],
            rows,
        )
        + "</div>"
    )


def render_oil_temp() -> None:
    render_machine(
        "Chiller Oil Temp",
        "chiller_oil_temp",
        "WCC-N-2-3",
        "temp",
        "Current Oil temp",
        "55 C",
        "55",
        "oil_temp.png",
        "Oil temp",
        {
            "WCC-N-1-1": 42.1,
            "WCC-N-2-3": 58.4,
            "WCC-N-2-5": 46.0,
            "WCC-S-1-1": 41.8,
            "WCC-S-3-2": 53.2,
            "WCC-S-3-4": 61.0,
        },
    )


def render_oil_press() -> None:
    render_machine(
        "Chiller Oil Pressure",
        "chiller_oil_press",
        "WCC-N-2-3",
        "dp",
        "Current Oil dP",
        "Low 12 / High 25 kPa",
        "12 / 25",
        "oil_press.png",
        "Oil dP",
        {
            "WCC-N-1-1": 18.2,
            "WCC-N-2-3": 9.4,
            "WCC-N-2-5": 17.1,
            "WCC-S-1-1": 16.8,
            "WCC-S-2-2": 8.1,
            "WCC-S-3-2": 19.0,
        },
    )


def render_current() -> None:
    render_machine(
        "Chiller Current",
        "chiller_current",
        "WCC-N-2-6",
        "fla",
        "Current Motor FLA",
        "Low 40% / High 95% FLA",
        "40 / 95",
        "current.png",
        "Motor FLA",
        {
            "WCC-N-1-1": 62,
            "WCC-N-2-5": 71,
            "WCC-N-2-6": 97,
            "WCC-S-1-3": 58,
            "WCC-S-3-2": 88,
            "WCC-S-3-5": 18,
        },
    )


RENDER = {
    "peak": render_peak,
    "makeup": render_makeup,
    "oil_temp": render_oil_temp,
    "oil_press": render_oil_press,
    "current": render_current,
}


st.set_page_config(
    page_title="KTDCS Risk Management",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: #f5f6f8;
  }
  header[data-testid="stHeader"], #MainMenu, footer,
  [data-testid="stToolbar"], [data-testid="stDecoration"] {
    display: none !important;
  }
  [data-testid="stMainBlockContainer"],
  .block-container {
    padding: 0 0 28px 0 !important;
    max-width: 100% !important;
  }
  [data-testid="stVerticalBlock"] { gap: 0.45rem; }
  [data-testid="stMarkdown"] { width: 100%; }
  [data-testid="stImage"] { padding: 10px 16px 0; line-height: 0; }
  [data-testid="column"] [data-testid="stImage"] { padding: 0; }
  [data-testid="stImage"] img {
    border-radius: 10px;
    width: 100%;
  }
  [data-testid="stElementToolbar"],
  [data-testid="stMain"] [data-testid="stBaseButton-header"],
  [data-testid="stMain"] [data-testid="stBaseButton-headerNoPadding"],
  [data-testid="stSidebarCollapseButton"],
  [data-testid="stBaseButton-headerNoPadding"] {
    display: none !important;
  }
  [data-testid="stHorizontalBlock"] {
    padding: 8px 16px 0;
    align-items: flex-start;
  }

  section[data-testid="stSidebar"] {
    background: #242f41 !important;
    width: 248px !important;
    min-width: 248px !important;
    border-right: none !important;
  }
  section[data-testid="stSidebar"] > div,
  [data-testid="stSidebarContent"],
  [data-testid="stSidebarUserContent"] {
    background: #242f41 !important;
  }
  [data-testid="stSidebarUserContent"] { padding: 14px 10px 48px 10px; }
  section[data-testid="stSidebar"] [data-testid="stButton"] { margin: 1px 0; }
  section[data-testid="stSidebar"] [data-testid="stButton"] button {
    background: transparent !important;
    color: #d5dde8 !important;
    border: none !important;
    box-shadow: none !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 8px !important;
    padding: 0.42rem 0.75rem !important;
    min-height: 0 !important;
    font-weight: 550 !important;
  }
  section[data-testid="stSidebar"] [data-testid="stButton"] button p {
    color: inherit !important;
    font-size: 14.5px !important;
    font-weight: 550 !important;
  }
  section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background: rgba(255,255,255,0.07) !important;
    color: #ffffff !important;
  }
  section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
  section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: #3d84c4 !important;
    color: #ffffff !important;
  }

  .brand { padding: 6px 10px 14px; }
  .brand .logo {
    color: #ffffff;
    font-size: 20px;
    font-weight: 750;
    letter-spacing: 0.04em;
  }
  .brand .sub { color: #9aabbd; font-size: 13px; margin-top: 2px; }
  .nav-label {
    color: #7e8fa3;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    padding: 0 10px 6px;
  }
  .side-foot {
    position: fixed;
    left: 16px;
    bottom: 14px;
    color: #8ea0b3;
    font-size: 12px;
    z-index: 10;
  }

  .topbar {
    height: 58px;
    background: #1d375a;
    color: #fff;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 20px;
  }
  .topbar .title { font-size: 20px; font-weight: 650; }
  .topbar .meta { font-size: 12.5px; color: #d5deea; }

  .kpis {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    padding: 14px 16px 0;
  }
  .kpi {
    background: #fff;
    border-radius: 8px;
    border-left: 4px solid #c5ced6;
    padding: 10px 14px 12px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    min-height: 92px;
  }
  .kpi.blue { border-left-color: #2f78b5; }
  .kpi.amber { border-left-color: #d3922a; }
  .kpi.green { border-left-color: #2f8f5b; }
  .kpi.red { border-left-color: #d04a4a; }
  .kpi.gray { border-left-color: #9aa3ad; }
  .kpi .k { font-size: 12.5px; color: #66768a; }
  .kpi .v {
    margin-top: 4px;
    font-size: 24px;
    font-weight: 750;
    color: #1b2430;
    line-height: 1.2;
    letter-spacing: -0.02em;
  }
  .kpi .v.long { font-size: 16px; letter-spacing: 0; }
  .kpi .s { margin-top: 3px; font-size: 12px; color: #8b97a6; }

  [data-testid="stMain"] [data-testid="stSelectbox"] {
    margin: 12px 16px 0 !important;
    background: #fff;
    border: 1px solid #e6ebf1;
    border-radius: 8px;
    padding: 6px 12px 8px;
  }
  [data-testid="stMain"] [data-testid="stSelectbox"] label,
  [data-testid="stMain"] [data-testid="stSelectbox"] label p {
    font-size: 12px !important;
    color: #7b8794 !important;
    font-weight: 500 !important;
  }
  [data-testid="stMain"] .react-aria-ComboBox > div {
    background: #ffffff !important;
    border: 1px solid #d0d7e2 !important;
    border-radius: 6px !important;
  }
  [data-testid="stMain"] .react-aria-ComboBox input {
    color: #1b2430 !important;
    -webkit-text-fill-color: #1b2430 !important;
    background: transparent !important;
  }
  [data-testid="stMain"] .react-aria-ComboBox button,
  [data-testid="stMain"] .react-aria-ComboBox svg {
    color: #526070 !important;
    fill: #526070 !important;
  }
  .picked { font-weight: 750; color: #1d4f91; }

  .banner {
    margin: 12px 16px 0;
    border-radius: 8px;
    padding: 10px 14px;
    font-size: 13.5px;
    font-weight: 650;
  }
  .banner.ok { background: #e5f6ec; color: #1c7a46; }
  .banner.bad { background: #fdeceb; color: #c23b3b; }
  .banner.neutral { background: #eef2f6; color: #526070; }
  .na { color: #8b97a6; font-weight: 650; }

  .pad { padding: 8px 16px 0; }
  .card {
    background: #fff;
    border: 1px solid #e6ebf1;
    border-radius: 10px;
    padding: 12px 14px 8px;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
  }
  .card-title { margin: 0 0 8px; font-size: 15px; font-weight: 750; color: #1b2430; }
  table.grid { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.grid th {
    text-align: left;
    background: #eef2f6;
    color: #526070;
    font-weight: 650;
    padding: 8px 10px;
  }
  table.grid td {
    padding: 8px 10px;
    color: #243040;
    border-top: 1px solid #eef1f5;
  }
  table.grid tbody tr:nth-child(even) td { background: #f8fafc; }
  .ok { color: #1f9d55; font-weight: 700; }
  .bad { color: #d14343; font-weight: 700; }

  .panel {
    background: #fff;
    border: 1px solid #e6ebf1;
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
  }
  .panel-h {
    background: #2c78b0;
    color: #fff;
    font-weight: 700;
    font-size: 14px;
    padding: 10px 14px;
  }
  .panel-b { padding: 12px 14px 14px; }
  .hint { margin: 0 0 10px; color: #66768a; font-size: 12.5px; }
  .fields { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 12px; }
  .field .lbl { font-size: 12px; color: #66768a; margin-bottom: 4px; }
  .field .box {
    display: flex;
    align-items: center;
    border: 1px solid #d5dde6;
    border-radius: 6px;
    overflow: hidden;
    background: #fff;
    min-height: 34px;
  }
  .field .box span {
    flex: 1;
    padding: 6px 8px;
    font-weight: 700;
    color: #1d2430;
    font-size: 14px;
  }
  .field .box em {
    padding: 6px 8px;
    color: #8a94a3;
    font-style: normal;
    font-size: 12px;
    background: #f7f9fb;
  }
  .subhead {
    margin: 14px 0 8px;
    font-size: 13.5px;
    font-weight: 750;
    color: #1b2430;
  }
  .subhead span { font-weight: 500; color: #7b8794; }
  .check-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0 12px; }
  .tick {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 13px;
    color: #243040;
    margin: 3px 0;
  }
  .tick i {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-style: normal;
    font-size: 11px;
    line-height: 1;
    flex: 0 0 15px;
  }
  .tick i.on { background: #2f9e57; color: #fff; }
  .tick i.off { background: #fff; border: 1.5px solid #c5ced8; }
  .actions { display: flex; gap: 8px; margin-top: 16px; }
  .btn {
    flex: 1;
    text-align: center;
    padding: 8px 6px;
    border-radius: 8px;
    font-size: 13.5px;
    font-weight: 700;
    cursor: default;
    user-select: none;
  }
  .btn.primary { background: #2f78b8; color: #fff; }
  .btn.dark { background: #2c3a4c; color: #fff; }
  .btn.ghost { background: #e7ebf0; color: #4b5563; }

  .stApp, .stApp p, .stApp div, .stApp span, .stApp a, .stApp th, .stApp td {
    font-family: "Segoe UI", "Helvetica Neue", sans-serif;
  }
</style>
""",
    unsafe_allow_html=True,
)

def select_page(page_id: str) -> None:
    st.query_params["page"] = page_id


page = st.query_params.get("page", "peak")
if page not in RENDER:
    page = "peak"

with st.sidebar:
    sidebar(page)

RENDER[page]()
