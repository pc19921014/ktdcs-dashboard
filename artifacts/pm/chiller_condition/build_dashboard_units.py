"""Build the chiller oil-temp, oil-pressure, and FLA panel used by the dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CSV_DIR = Path(r"C:\Users\peter\Downloads\20260929\20260929 (2)\20260929")
OUT = Path(__file__).resolve().parent / "dashboard_units.parquet"

MACHINES = [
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


def read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df.set_index("Timestamp").sort_index()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def column_compressor(name: str) -> str | None:
    text = name.upper().replace(" ", "_")
    has_p1 = "P1" in text or "#1" in name
    has_p2 = "P2" in text or "#2" in name
    if has_p1 and not has_p2:
        return "P1"
    if has_p2 and not has_p1:
        return "P2"
    # Dual machines without P1/P2 labels use circuit 01 / 02 on the oil and load tags.
    if any(tok in text for tok in ("OIL", "LOAD", "FLA", "RUNTIME")):
        if "_01_" in text or text.endswith("_01") or "HL_01" in text:
            return "P1"
        if "_02_" in text or text.endswith("_02") or "HL_02" in text:
            return "P2"
    return None


def candidate_columns(frames: list[pd.DataFrame], compressor: str | None, needles: tuple[str, ...]) -> list[tuple[str, pd.Series]]:
    found: list[tuple[str, pd.Series]] = []
    for df in frames:
        for col in df.columns:
            label = str(col)
            low = label.lower()
            if not any(needle in low for needle in needles):
                continue
            tagged = column_compressor(label)
            if compressor is None:
                # Single-compressor machines still publish the oil dP tag as circuit 01.
                if tagged not in (None, "P1"):
                    continue
            elif tagged not in (None, compressor):
                continue
            found.append((label, numeric(df[col])))
    return found


def pick_oil_temp(cands: list[tuple[str, pd.Series]]) -> pd.Series | None:
    scored = []
    for name, series in cands:
        valid = series[(series >= 20) & (series <= 90)]
        if valid.empty:
            continue
        prefer = 2 if "oil temperature" in name.lower() or name.upper().endswith("OILTEMP") or "._HL_OILTEMP" in name.upper() or "_HL_OILTEMP" in name.upper() else 1
        scored.append((prefer, int(valid.count()), float(valid.median()), series))
    if not scored:
        return None
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][3]


def pick_oil_dp(cands: list[tuple[str, pd.Series]]) -> pd.Series | None:
    scored = []
    for name, series in cands:
        running = series[series >= 50]
        if running.empty:
            continue
        median = float(running.median())
        if not 80 <= median <= 400:
            continue
        scored.append((int(running.count()), median, series))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][2]


def pick_fla(cands: list[tuple[str, pd.Series]]) -> pd.Series | None:
    scored = []
    for name, series in cands:
        low = name.lower()
        if "ovrload" in low or "overload" in low:
            continue
        running = series[series >= 10]
        if running.empty:
            continue
        median = float(running.median())
        if not 10 <= median <= 120:
            continue
        scored.append((int(running.count()), series))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def pick_related(frames: list[pd.DataFrame], compressor: str | None, needles: tuple[str, ...]) -> pd.Series | None:
    cands = candidate_columns(frames, compressor, needles)
    if not cands and compressor is not None:
        cands = candidate_columns(frames, None, needles)
    best = None
    best_n = -1
    hours = needles == ("running hours", "runtime")
    for _, series in cands:
        if hours:
            valid = series[(series > 0) & (series < 200_000)]
            n = int(valid.count())
        else:
            n = int(series.notna().sum())
        if n > best_n:
            best = series
            best_n = n
    return best


def machine_frames(machine: str) -> list[pd.DataFrame]:
    plant = "NP" if "-N-" in machine else "SP"
    frames = []
    for kind in ("High Level Status", "Hard-wired Status"):
        df = read_csv(CSV_DIR / f"{plant} Chiller {kind} {machine}.csv")
        if df is not None:
            frames.append(df)
    return frames


def is_dual(frames: list[pd.DataFrame]) -> bool:
    seen = set()
    needles = ("oil temperature", "oil supply temperature", "oiltemp", "oil pressure", "oildpres", "motor loading", "motor fla", "hl_load")
    for df in frames:
        for col in df.columns:
            low = str(col).lower()
            if not any(needle in low for needle in needles):
                continue
            tagged = column_compressor(str(col))
            if tagged:
                seen.add(tagged)
    return seen == {"P1", "P2"}


def build_unit(machine: str, compressor: str | None, frames: list[pd.DataFrame]) -> pd.DataFrame:
    unit = machine if compressor is None else f"{machine} {compressor}"
    oil_temp = pick_oil_temp(
        candidate_columns(frames, compressor, ("oil temperature", "oil supply temperature", "oiltemp"))
    )
    oil_dp = pick_oil_dp(candidate_columns(frames, compressor, ("oil pressure", "oildpres")))
    fla = pick_fla(candidate_columns(frames, compressor, ("motor loading", "motor fla", "hl_load", "fla")))
    index = None
    for series in (oil_temp, oil_dp, fla):
        if series is not None:
            index = series.index if index is None else index.union(series.index)
    if index is None:
        return pd.DataFrame()
    out = pd.DataFrame(index=index)
    out["oil_temp"] = oil_temp.reindex(index) if oil_temp is not None else pd.NA
    out["oil_dp"] = oil_dp.reindex(index) if oil_dp is not None else pd.NA
    out["fla"] = fla.reindex(index) if fla is not None else pd.NA
    related = {
        "running_hours": ("running hours", "runtime"),
        "chw_supply": ("chilled water supply",),
        "chw_return": ("chilled water return",),
        "cdw_supply": ("condensing water supply",),
        "cdw_return": ("condensing water return",),
        "evap_pressure": ("evaporator pressure", "evap_pres"),
        "cond_pressure": ("condenser pressure", "cdpres"),
    }
    for key, needles in related.items():
        series = pick_related(frames, compressor, needles)
        out[key] = series.reindex(index) if series is not None else pd.NA
    out = out.apply(pd.to_numeric, errors="coerce")
    out = out.resample("15min").mean()
    out["unit"] = unit
    out["machine"] = machine
    out["plant"] = "North" if "-N-" in machine else "South"
    out["compressor"] = compressor or ""
    return out.reset_index().rename(columns={"index": "Timestamp"})


def main() -> None:
    frames_out = []
    for machine in MACHINES:
        frames = machine_frames(machine)
        if not frames:
            print("missing", machine)
            continue
        compressors = ["P1", "P2"] if is_dual(frames) else [None]
        for compressor in compressors:
            unit_df = build_unit(machine, compressor, frames)
            if unit_df.empty:
                print("no series", machine, compressor)
                continue
            frames_out.append(unit_df)
            latest = unit_df.dropna(subset=["oil_temp", "oil_dp", "fla"], how="all").tail(1)
            print(
                unit_df["unit"].iloc[0],
                "rows",
                len(unit_df),
                "temp",
                None if latest.empty else round(float(latest["oil_temp"].iloc[0]), 1) if pd.notna(latest["oil_temp"].iloc[0]) else None,
                "dp",
                None if latest.empty else (round(float(latest["oil_dp"].iloc[0]), 1) if pd.notna(latest["oil_dp"].iloc[0]) else None),
                "fla",
                None if latest.empty else (round(float(latest["fla"].iloc[0]), 1) if pd.notna(latest["fla"].iloc[0]) else None),
            )
    panel = pd.concat(frames_out, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(OUT, index=False)
    print("wrote", OUT, "rows", len(panel), "units", panel["unit"].nunique())


if __name__ == "__main__":
    main()
