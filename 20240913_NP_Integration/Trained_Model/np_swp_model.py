"""NP seawater side: P3 (三廠) supply, SWP-AN-01..10.

North Plant runs TWO separate condenser systems and they cannot be mixed:

  * seawater loop -- chillers 2-1 / 2-3 / 2-7 / 2-8, fed by Plant 3 through
    ten pumps (SWP-AN-01..06 rated 647 kW, SWP-AN-07..10 rated 75 kW)
  * cooling-tower loop -- every other chiller, served by CP + CT

We hold no measured data for the P3 pumps: no frequency, no power, no flow.
The only thing available is the affinity-law estimate

    P(kW) = (Hz / 50)^3 * rated_kW

and the condenser-water flow each chiller needs (NDCS boundarySetting.xlsx,
"Condenser Water Flow (L/s)"): 2-1 = 400, 2-3 = 800, 2-7 = 800, 2-8 = 800.

The seawater supply is FINITE and configurable:

    NP_SWP_CAP_LPS=0     unlimited (historical behaviour)
    NP_SWP_CAP_LPS=800   one 800 L/s machine, or 2-1 alone
    NP_SWP_CAP_LPS=1600  at most two of 2-3/2-7/2-8, or any two mixed

Flow scales with speed (affinity), so delivering ``flow`` out of the full-bank
capacity ``cap`` runs every pump at ``hz = 50 * flow / cap`` and draws
``sum(rated) * (flow / cap)^3``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

CURVES_PATH = Path(__file__).resolve().parent / "np_swp_curves.json"

# SWP-AN-01..06 then 07..10
SWP_PUMPS = [(f"AN-{i:02d}", 647.0) for i in range(1, 7)] + \
            [(f"AN-{i:02d}", 75.0) for i in range(7, 11)]
SWP_TOTAL_RATED = sum(kw for _, kw in SWP_PUMPS)          # 4182 kW

# Condenser water flow required per seawater-cooled chiller (L/s).
# Kept for the supply-cap check. Pricing uses SEA_LPS_PER_MW * cooling.
SEA_COND_FLOW = {"2-1": 400.0, "2-3": 800.0, "2-7": 800.0, "2-8": 800.0}
# 2025 operator hours, heat-balance median on the seawater machines.
SEA_LPS_PER_MW = 108.9


def sea_flow_from_cooling(q_kw: float) -> float:
    if not np.isfinite(q_kw) or q_kw <= 0:
        return 0.0
    return SEA_LPS_PER_MW * float(q_kw) / 1000.0


def swp_power_array(flow_lps: np.ndarray, cap_lps: float = 0.0) -> np.ndarray:
    """Vector form of swp_power_kw. Same (Hz/50)^3 table, indexed by flow."""
    flow = np.asarray(flow_lps, dtype=float)
    out = np.zeros_like(flow)
    pos = np.isfinite(flow) & (flow > 0)
    if cap_lps and cap_lps > 0:
        pos = pos & (flow <= cap_lps + 1e-6)
        out = np.where(np.isfinite(flow) & (flow > cap_lps + 1e-6), np.inf, out)
    if not pos.any():
        return out
    if _C.get("x"):
        out[pos] = np.interp(flow[pos], np.asarray(_C["x"], float), np.asarray(_C["kw"], float))
        return out
    base = cap_lps if cap_lps and cap_lps > 0 else flow[pos]
    out[pos] = SWP_TOTAL_RATED * (flow[pos] / base) ** 3
    return out


def swp_capacity_lps() -> float:
    """Configured seawater supply limit in L/s; <= 0 means unlimited."""
    try:
        return float(os.getenv("NP_SWP_CAP_LPS", "0") or 0.0)
    except ValueError:
        return 0.0


def sea_demand(ids) -> float:
    """Condenser water (seawater) flow needed by these chillers."""
    return float(sum(SEA_COND_FLOW.get(u, 0.0) for u in ids))


def _load_curve(path: Path | None = None) -> dict:
    p = Path(path) if path else CURVES_PATH
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[SWP] measured curve unavailable ({e}); falling back to the affinity estimate")
        return {}


_CURVE = _load_curve()
_C = _CURVE.get("curve_demand_to_kw", {}) if _CURVE else {}


def measure_available() -> bool:
    return bool(_C.get("x"))


def swp_power_kw(flow_lps: float, cap_lps: float) -> float:
    """Seawater pump power for a given condenser demand.

    Measured table first (P3 frequency data: 0 L/s -> 2.8 kW, 800 -> 166,
    1600 -> 321, 2000 -> 551, only AN-01..06 run, ~27 Hz). Falls back to the
    affinity estimate when the curve file is missing.

    Returns 0 for zero demand and NaN when the demand exceeds the supply.
    """
    if not flow_lps or flow_lps <= 0:
        return 0.0
    if cap_lps is not None and cap_lps > 0 and flow_lps > cap_lps + 1e-6:
        return float("nan")
    if _C.get("x"):
        return float(np.interp(float(flow_lps),
                               np.asarray(_C["x"], float),
                               np.asarray(_C["kw"], float)))
    base = cap_lps if (cap_lps and cap_lps > 0) else flow_lps
    return float(SWP_TOTAL_RATED * (flow_lps / base) ** 3)


def swp_pumps_for(flow_lps: float) -> float:
    """Expected number of P3 pumps running at this demand (measured)."""
    if not _C.get("x") or not flow_lps or flow_lps <= 0:
        return 0.0
    return float(np.interp(float(flow_lps),
                           np.asarray(_C["x"], float),
                           np.asarray(_C["pumps"], float)))


def describe() -> str:
    cap = swp_capacity_lps()
    m = _CURVE.get("measured", {}) if _CURVE else {}
    if m:
        meas = (f"measured: mean {m.get('mean_pumps_on')} pumps / "
                f"{m.get('mean_kw')} kW, p90 {m.get('p90_kw')} kW, "
                f"corr(demand)={m.get('corr_kw_vs_demand')}")
    else:
        meas = "measured curve MISSING - using the affinity estimate"
    return (f"SWP: {len(SWP_PUMPS)} P3 pumps, {SWP_TOTAL_RATED:.0f} kW rated bank, "
            f"capacity={'unlimited' if cap <= 0 else f'{cap:.0f} L/s'}  |  {meas}")
