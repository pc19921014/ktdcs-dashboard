"""MPC chiller-combo picker for the NP plant (SP-shaped).

Stage-1 replacement for GSO_pow: exhaustive enumeration of N1+N2 combos
scored by per-chiller p(q) grids plus CHPP(+CP/CT) aux, with an H-hour
look-ahead. Anti-switch = capacity margin + hysteresis + inertia + dwell.

Stage-2 CHPP: phase-parity min-kW then add cheapest pumps until nameplate
flow covers the hour's CHW L/s, with the same B_joint ratchet as SP
(recommend_pumps_for_hour). GSO_ChiPump is not used when this picker is on.

Path policy (NP_MPC_RULES, default ``path``):
  This hour's predicted Q/flow is a hard gate. If the current plant
  cannot carry it, add as many machines as needed now (hour0_jump).
  Dest TARGET (6h peak on a climb, trough on a drop) only steers the
  path after this hour already covers. TARGET is chosen from combos
  that are legal this hour; a trough five hours out cannot authorize
  a short plant.
  When this hour is covered, each hour takes one step toward TARGET.
  The ±1 cap breaks only at a next-hour jump above NP_MPC_DEMAND_JUMP
  (default 50% up or down), and only if one machine per hour still
  cannot arrive. On a drop, dump extras toward TARGET if this hour
  still covers. If dest mincap deadlocks every -1, drop two or more
  (this-hour cap still binds). A stopped chiller cannot restart
  inside NP_MPC_MINOFF (default = min_run).
  ``local`` is the 2026-08 monotone add/drop; ``legacy`` is
  dwell/inertia/hysteresis only.

Env knobs (NP_ prefix; defaults match SP July-2026 winner):
  NP_MPC_HOURS=6  NP_MPC_MARGIN=0.05  NP_MPC_HYST=0
  NP_MPC_INERTIA=0.03  NP_MPC_DWELL=0 (wall-clock hours, not jobs)
  NP_MPC_GROW_SLACK=0.10
  NP_MPC_PUMP_KW=1  NP_MPC_FLOW_FILTER=0
  NP_MPC_PUMP_HYST=0.10  NP_MPC_PUMP_DWELL=4
  NP_MPC_FLOW_HEADROOM=1  NP_MPC_MAX_COMBO=6
  NP_MPC_TARGET_CONFIRM=1  NP_MPC_DEMAND_JUMP=0.50
  NP_BOUNDARY_XLSX=.../20260821 NDCS boundarySetting.xlsx
  Chiller maxFlow = Max. CHW (no x1.2). Annex = Max. Cooling Capacity.
"""
from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Fallback annex / flow if OptMethod is not passed in (boundarySetting.xlsx)
# ---------------------------------------------------------------------------
ANNEX = {
    "1-1": 4395.0, "1-2": 4395.0, "1-3": 1400.0, "1-4": 1400.0,
    "2-1": 8792.0, "2-2": 8792.0, "2-3": 17585.0, "2-4": 8792.0,
    "2-5": 17585.0, "2-6": 17585.0, "2-7": 17585.0, "2-8": 17585.0,
}
MIN_CAP = {
    "1-1": 1344.0, "1-2": 1344.0, "1-3": 672.0, "1-4": 672.0,
    "2-1": 2688.0, "2-2": 2688.0, "2-3": 6720.0, "2-4": 2688.0,
    "2-5": 6720.0, "2-6": 6720.0, "2-7": 6720.0, "2-8": 6720.0,
}
CHILLER_MAXFLOW = {
    "1-1": 170.3, "1-2": 170.3, "1-3": 54.6, "1-4": 54.6,
    "2-1": 340.6, "2-2": 340.6, "2-3": 681.2, "2-4": 340.6,
    "2-5": 681.2, "2-6": 681.2, "2-7": 681.2, "2-8": 681.2,
}
# Phase-3 is out of the N1+N2 catalogue. 2-3/2-8 are the user ban
# (dead meter / measured-worst). Do NOT inherit production
# chiller_Exception.txt (that file still lists 2-5/2-7/2-8 for GSO).
EXCEPT = {"2-3", "2-8", "3-1", "3-2", "3-3"}
SEA = {"2-1", "2-3", "2-7", "2-8"}  # seawater-cooled: no CT aux
LARGE_CAP_MIN = 10_000.0
MIN_FRAC = 0.20
CHW_FLOW_HEADROOM = float(os.getenv("NP_MPC_FLOW_HEADROOM", "1"))
_NDCS_XLSX = (
    Path(__file__).resolve().parents[1]
    / "Input" / "parameter" / "20260821 NDCS boundarySetting.xlsx"
)
_K_COOL = 4.18
_DT_NOM = 6.1
MAX_COMBO_SIZE = int(os.getenv("NP_MPC_MAX_COMBO", "8"))
GRID_N = 150
ALLOC_STEP_KWR = float(os.getenv("NP_MPC_ALLOC_STEP_KWR", "200"))
_QOPT_REQUESTED = os.getenv("NP_MPC_QOPT_POWER", "1").strip().lower() \
    not in ("0", "false", "no", "off")
MARGINAL_ALLOC = os.getenv(
    "NP_MPC_MARGINAL_ALLOC", "1" if _QOPT_REQUESTED else "0"
).strip().lower() not in ("0", "false", "no", "off")
COP_FALLBACK = 5.5
# Condenser inlet temperature levels for the 2-D p(q, tci) grids. Freezing
# the condenser temperature was the dominant model error (plant MAPE 20%
# frozen vs 13% at measured temperature). Levels must cover the observed
# range: plant condens_supply runs 16-33C (winter p05 ~18C), so a floor of
# 22C would clamp the whole winter and over-predict by ~20%.
TCI_LEVELS_TOWER = (16.0, 19.0, 22.0, 25.0, 28.0, 31.0, 34.0)
# Same span as the tower loop. Clamping seawater at 28C made 2-1 look
# ~7-15% cheaper than the booster at summer 30C inlet.
TCI_LEVELS_SEA = (16.0, 19.0, 22.0, 25.0, 28.0, 31.0, 34.0)
# Default power curve for admitted units. Trained 2026-01..06, July holdout
# beat the LGB grid (2-2 MAPE 2.8% vs 21.6%; 2-5 3.7% vs 8.0%).
# P = b0 + b1*x + b2*x^2 + b3*x*clip((tci-16)/18), x=q/annex.
# tci is condenser INLET (~30C loop). Chilled-water supply (~5C setpoint)
# is the evaporator side; it barely moves, so it is not a second axis.
# Live ranking uses 2-2/2-4/2-5/2-6 only (>=84 July holdout hours, lower MAPE).
# 2-3 / 2-8 stay in EXCEPT. Curves are here so COP maps / later unban can
# reuse the same P(q, tci) form. 2-3: 2025-07+ (n=271), hold MAPE ~39%.
# 2-8: 2025-07+ (n=702), hold MAPE ~9%; b1=b2=0 because tci sits near 29C.
QOPT_POWER = {
    "1-1": (120.4673225, 304.7637866, 0.0, 271.4079031),
    "1-2": (125.7742767, 273.0163405, 0.0, 319.2959884),
    "2-1": (162.8494848, 0.0, 0.0, 1521.8967905),
    "2-2": (323.4498374, 0.0, 0.0, 1477.8971738),
    "2-4": (187.9133334, 0.0, 502.8838484, 872.5386351),
    "2-5": (106.1859726, 2071.3626475, 0.0, 641.9171992),
    "2-6": (45.1422276, 2787.3831441, 235.0629818, 0.0),
    "2-7": (331.7306332, 2828.5787065, 0.0, 0.0),
    "2-3": (0.0, 0.0, 7336.1779750, 400.6913313),
    "2-8": (700.3367164, 0.0, 0.0, 2390.7835699),
}
# LGB p(q) at frozen condenser T often lands in one leaf (2-5: 2327 kW
# from min to max). Reject that and the equally-wrong linear .sav.
_GRID_REL_SPAN = 0.12
_COP_LO = 3.8
# Cold condenser water legitimately pushes COP past 10 (a 17 MW machine at
# 16C inlet draws ~1.2 MW -> COP ~14). The flat-grid guard is the span
# check in _grid_sane; COP_HI only guards against nonsense, so keep it wide.
_COP_HI = 14.0

# Per-running-chiller aux when pump_kw catalogue is off (July 2026 medians).
AUX_CHPP = 40.0
# Measured: ~60 kW per running CP pump; CT is staged on load, see aux_model.
AUX_CP = float(os.getenv("NP_MPC_AUX_CP", "55.0"))
AUX_CT = float(os.getenv("NP_MPC_AUX_CT", "30.0"))  # tower machines only

# CHPP nameplate max CHW flow (L/s) @ ~50 Hz — same numbers as pump analysis.
CHPP_IDS = [
    "1-1", "1-2", "1-3", "1-4",
    "2-1", "2-2", "2-3", "2-4",
    "2-5", "2-6", "2-7", "2-8",
]
CHPP_MAXFLOW = {
    "1-1": 131.0, "1-2": 131.0, "1-3": 42.0, "1-4": 42.0,
    "2-1": 263.0, "2-2": 263.0, "2-3": 524.0, "2-4": 262.0,
    "2-5": 524.0, "2-6": 524.0, "2-7": 524.0, "2-8": 524.0,
}
CHPP_KW = {
    "1-1": 28.0, "1-2": 28.0, "1-3": 15.0, "1-4": 15.0,
    "2-1": 80.0, "2-2": 80.0, "2-3": 160.0, "2-4": 80.0,
    "2-5": 160.0, "2-6": 160.0, "2-7": 160.0, "2-8": 160.0,
}
CHPP_HZ_MIN = 30.0
CHPP_HZ_MAX = 50.0
PUMP_HYST = float(os.getenv("NP_MPC_PUMP_HYST", "0.10"))
PUMP_DWELL = int(os.getenv("NP_MPC_PUMP_DWELL", "4"))


def _swp_model():
    """P3 seawater supply model (finite flow limit + affinity-law power)."""
    try:
        import np_swp_model as m  # type: ignore
    except Exception:
        try:
            from . import np_swp_model as m  # type: ignore
        except Exception as e:
            print(f"[SWP] seawater model unavailable ({e}); seawater unbounded")
            return None
    return m


def _chpp_engine():
    """Measured-curve CHPP dispatcher, or None to keep the legacy path.

    Imported lazily so a missing/corrupt curve file can never stop the picker.
    """
    try:
        from np_chpp_dispatch import get_engine  # type: ignore
    except Exception:
        try:
            from .np_chpp_dispatch import get_engine  # type: ignore
        except Exception as e:
            print(f"[MPC] CHPP dispatch module unavailable ({e}); legacy pumps")
            return None
    return get_engine()


def _cpct_engine():
    """CP/CT staging dispatcher, or None to keep the parity derivation."""
    try:
        from np_cpct_dispatch import get_engine  # type: ignore
    except Exception:
        try:
            from .np_cpct_dispatch import get_engine  # type: ignore
        except Exception as e:
            print(f"[MPC] CP/CT dispatch module unavailable ({e}); parity stays")
            return None
    return get_engine()


def _tower_engine():
    """Cooling-tower thermal model, or None to keep tci exogenous."""
    try:
        from np_tower_model import get_engine  # type: ignore
    except Exception:
        try:
            from .np_tower_model import get_engine  # type: ignore
        except Exception as e:
            print(f"[MPC] tower model module unavailable ({e}); tci exogenous")
            return None
    return get_engine()


def _short_id(raw) -> str:
    s = str(raw).strip().replace("_", "-")
    parts = s.split("-")
    if len(parts) >= 2:
        return "-".join(parts[-2:])
    return s


def _ndcs_uid(raw) -> str:
    s = str(raw).strip().upper().replace("_", "-")
    for tok in (" CS", " VS", "CS", "VS"):
        s = s.replace(tok, "")
    parts = [p for p in s.split("-") if p]
    if len(parts) >= 2 and parts[-1].isdigit() and parts[-2].isdigit():
        return f"{parts[-2]}-{parts[-1]}"
    return _short_id(raw)


def load_ndcs_bounds(path=None) -> dict:
    """Chiller annex / mincap / Max. CHW from the 20260821 NDCS workbook.

    Does not touch OptMethod pump/CT sheets. Missing file → empty dict.
    """
    raw = os.getenv("NP_BOUNDARY_XLSX", "").strip()
    xlsx = Path(raw) if raw else Path(path) if path else _NDCS_XLSX
    if not xlsx.is_file():
        print(f"[MPC] NDCS bounds missing: {xlsx}")
        return {}
    import pandas as pd
    xl = pd.read_excel(xlsx, sheet_name="Chiller")
    min_cols = [c for c in xl.columns if str(c).startswith("Min. Cooling Capacity")]
    if "Max. Cooling Capacity (kWr)" not in xl.columns or "Max. CHW flow (L/s)" not in xl.columns:
        print(f"[MPC] NDCS sheet missing Max. Cooling / Max. CHW columns: {list(xl.columns)}")
        return {}
    min_col = min_cols[0] if min_cols else None
    out = {}
    for _, row in xl.iterrows():
        uid = _ndcs_uid(row["Chiller"])
        if not uid or not uid[0].isdigit():
            continue
        b = {
            "annex": float(row["Max. Cooling Capacity (kWr)"]),
            "maxflow": float(row["Max. CHW flow (L/s)"]),
        }
        if min_col is not None:
            b["mincap"] = float(row[min_col])
        # motor count drives the legal load bands: a 2-motor machine runs
        # either on one motor between min and max/2, or on both between
        # min*2 and max, with the band between them unreachable
        try:
            n = int(float(row.get("Number of motor", 1) or 1))
        except (TypeError, ValueError):
            n = 1
        b["motors"] = max(1, n)
        out[uid] = b
    print(f"[MPC] NDCS bounds {xlsx.name}  units={len(out)}  headroom={CHW_FLOW_HEADROOM}")
    return out


def _aux_kw(uid: str) -> float:
    base = AUX_CHPP + AUX_CP
    return base if uid in SEA else base + AUX_CT


def _tier(uid: str, annex: dict) -> int:
    return 2 if annex.get(uid, 0) >= LARGE_CAP_MIN else 1


def _tonnage_tier(uid: str, annex: dict) -> str:
    """Same-size class for a one-step swap: T < S < M < L."""
    a = float(annex.get(uid, 0))
    if a >= LARGE_CAP_MIN:
        return "L"
    if a >= 7000.0:
        return "M"
    if a >= 3000.0:
        return "S"
    return "T"


def _pav_increasing(y: np.ndarray) -> np.ndarray:
    """Pool Adjacent Violators: closest non-decreasing sequence (L2).

    ``maximum.accumulate`` copies a local peak forward (2-5 25C spike
    became the 28-31C floor, +10..25% at July inlet). PAV averages the
    violating block instead of cloning the peak.
    """
    y = np.asarray(y, dtype=float)
    n = int(y.size)
    if n <= 1:
        return y.copy()
    w: list[float] = []
    v: list[float] = []
    c: list[int] = []
    for yi in y:
        w.append(1.0)
        v.append(float(yi))
        c.append(1)
        while len(v) >= 2 and v[-2] > v[-1] + 1e-12:
            tot = w[-2] * v[-2] + w[-1] * v[-1]
            ww = w[-2] + w[-1]
            cc = c[-2] + c[-1]
            w.pop()
            v.pop()
            c.pop()
            w[-1] = ww
            v[-1] = tot / ww
            c[-1] = cc
    out = np.empty(n, dtype=float)
    k = 0
    for vi, ci in zip(v, c):
        out[k:k + ci] = vi
        k += ci
    return out


def _isotonic_along_t(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[0] <= 1:
        return P
    out = np.empty_like(P)
    for j in range(P.shape[1]):
        out[:, j] = _pav_increasing(P[:, j])
    return out


def _grid_sane(q, p) -> bool:
    if p is None:
        return False
    q = np.asarray(q, dtype=float)
    p = np.asarray(p, dtype=float)
    if p.size != q.size or not np.isfinite(p).any():
        return False
    med = float(np.nanmedian(p))
    if med <= 1.0:
        return False
    rel = (float(np.nanmax(p)) - float(np.nanmin(p))) / med
    if rel < _GRID_REL_SPAN:
        return False
    mid = float(p[len(p) // 2])
    if mid <= 0:
        return False
    cop = float(q[len(q) // 2]) / mid
    return _COP_LO <= cop <= _COP_HI


def _cond_flow(uid: str) -> float:
    """Condenser-water flow (L/s) for the condenser dT estimate."""
    try:
        from np_cpct_dispatch import COND_FLOW  # type: ignore
        v = float(COND_FLOW.get(uid, 0.0))
        if v > 0:
            return v
    except Exception:
        pass
    return {"1-1": 252.0, "1-2": 252.0, "1-3": 81.0, "1-4": 81.0,
            "2-1": 400.0, "2-2": 501.0, "2-3": 800.0, "2-4": 503.0,
            "2-5": 1006.0, "2-6": 1006.0, "2-7": 800.0, "2-8": 800.0}.get(uid, 500.0)


def _cond_dt(q: np.ndarray, flow_lps: float) -> np.ndarray:
    """Condenser water temperature rise: heat rejection over flow."""
    p0 = np.asarray(q, dtype=float) / COP_FALLBACK
    return (np.asarray(q, dtype=float) + p0) / (_K_COOL * max(flow_lps, 1.0))


def _predict_t(model, q, tci: float, flow_lps: float):
    """p(q) at one condenser inlet temperature; tco = tci + dT(q)."""
    q = np.asarray(q, dtype=float)
    tco = tci + _cond_dt(q, flow_lps)
    X = np.column_stack([q, np.full(len(q), tci), tco])
    try:
        pred = np.asarray(model.predict(X), dtype=float).reshape(-1)
    except Exception:
        return None
    if pred.size != len(q) or not np.isfinite(pred).any():
        return None
    return np.clip(pred, 0.0, None)


def _convex_power_row(row: np.ndarray) -> np.ndarray:
    """Project one uniform-grid P(Q) row to monotone convex, preserving ends.

    Tree models make staircase curves whose local negative/zero slopes are
    harmless for prediction but disastrous for economic dispatch. PAVA on
    adjacent slopes removes those fake valleys without inventing a nameplate
    COP or changing the row's minimum/full-load predictions.
    """
    y = np.asarray(row, dtype=float)
    if y.size < 3 or not np.isfinite(y).all():
        return y.copy()
    slopes = np.diff(y)
    vals: list[float] = []
    weights: list[int] = []
    for raw in slopes:
        vals.append(float(raw))
        weights.append(1)
        while len(vals) >= 2 and vals[-2] > vals[-1]:
            w = weights[-2] + weights[-1]
            v = (vals[-2] * weights[-2] + vals[-1] * weights[-1]) / w
            vals[-2:] = [v]
            weights[-2:] = [w]
    projected = np.concatenate([
        np.full(w, max(0.0, v), dtype=float)
        for v, w in zip(vals, weights)
    ])
    target = max(float(y[-1] - y[0]), 0.0)
    total = float(projected.sum())
    if target <= 0 or total <= 1e-12:
        return np.linspace(float(y[0]), max(float(y[-1]), float(y[0])), y.size)
    projected *= target / total
    return np.r_[float(y[0]), float(y[0]) + np.cumsum(projected)]


class ChillerGrid:
    """2-D p(q, tci) grid; bilinear np.interp lookup.

    predict(X) takes X[:, 0] = per-machine load q and X[:, 1] = condenser
    inlet temperature. Legacy callers pass q**2 or NaN in column 2 - any
    value outside the grid's temperature range clamps to the middle level,
    which reproduces the old frozen-temperature behaviour.
    """

    def __init__(self, grid_q, grid_p, tci_levels=None, convex=None):
        self._g = np.asarray(grid_q, dtype=float)
        P = np.asarray(grid_p, dtype=float)
        if P.ndim == 1:
            P = P[None, :]
        self._p_raw = P.copy()
        shape_on = os.getenv(
            "NP_MPC_CONVEX_POWER", "1" if MARGINAL_ALLOC else "0"
        ).strip().lower() \
            not in ("0", "false", "no", "off")
        if convex is not None:
            shape_on = bool(convex)
        if shape_on:
            P = np.stack([_convex_power_row(row) for row in P])
        self._p = P
        if tci_levels is None:
            tci_levels = [float("nan")]
        self._t = np.asarray(tci_levels, dtype=float)
        self._tmid = float(self._t[len(self._t) // 2]) if len(self._t) else 30.0
        self.scale = 1.0

    def stamp_meter_leaf(self, q0: float, q1: float, p0: float, slope: float) -> None:
        """Replace one flat GBM leaf with the meter line on that load band.

        The leaf is the points at or left of q1 whose power matches the flat
        value. Power there becomes p0 + slope*(q-q0). Later points only rise,
        so the dispatcher no longer sees a zero marginal cost.
        """
        q = self._g
        for r in range(self._p.shape[0]):
            row = self._p[r]
            inside = (q >= q0) & (q <= q1)
            if not inside.any():
                continue
            flat = float(np.median(row[inside]))
            leaf = (q <= q1) & (np.abs(row - flat) < 30.0)
            target = p0 + slope * (q - q0)
            row = row.copy()
            row[leaf] = target[leaf]
            self._p[r] = np.maximum.accumulate(row)

    def stamp_segment(self, q0: float, q1: float, p0: float, slope: float) -> None:
        """Put the meter line on [q0, q1] only. Do not let a higher left edge lift it."""
        q = self._g
        end = p0 + slope * (q1 - q0)
        for r in range(self._p.shape[0]):
            row = self._p[r].copy()
            inside = (q >= q0) & (q <= q1)
            row[inside] = p0 + slope * (q[inside] - q0)
            right = q > q1
            row[right] = np.maximum(row[right], end)
            self._p[r] = row

    def extend_slope(self, q_from: float, slope: float) -> None:
        """From q_from to the top, rise at `slope` if the curve is flatter than that."""
        q = self._g
        for r in range(self._p.shape[0]):
            row = self._p[r].copy()
            p_from = float(np.interp(q_from, q, row))
            above = q > q_from
            row[above] = np.maximum(row[above], p_from + slope * (q[above] - q_from))
            self._p[r] = row

    def extend_from_segment(self, q_ref: float, q_from: float) -> None:
        """Continue the q_ref..q_from slope past q_from. Points at or below q_from stay."""
        q = self._g
        width = q_from - q_ref
        if width <= 1.0:
            return
        for r in range(self._p.shape[0]):
            row = self._p[r].copy()
            p_ref = float(np.interp(q_ref, q, row))
            p_from = float(np.interp(q_from, q, row))
            slope = max((p_from - p_ref) / width, 0.0)
            above = q > q_from
            row[above] = p_from + slope * (q[above] - q_from)
            self._p[r] = row

    def add_above(self, q_min: float, kw: float) -> None:
        """Lift the curve by a fixed kilowatt amount from q_min upward."""
        above = self._g >= q_min
        for r in range(self._p.shape[0]):
            row = self._p[r].copy()
            row[above] = row[above] + kw
            self._p[r] = np.maximum.accumulate(row)

    def multiply(self, factor: float) -> None:
        """Scale the stored curve. Independent of the runtime calibrator."""
        self._p *= float(factor)
        self._p_raw *= float(factor)

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float).reshape(-1, 2)
        q = X[:, 0]
        t = X[:, 1].copy()
        bad = ~np.isfinite(t) | (np.abs(t) > 100.0)
        t[bad] = self._tmid
        pq = np.stack([np.interp(q, self._g, row) for row in self._p], axis=1)
        if pq.shape[1] == 1:
            raw = pq[:, 0]
        else:
            tc = np.clip(t, self._t[0], self._t[-1])
            raw = np.array([np.interp(tc[i], self._t, pq[i]) for i in range(len(q))])
        s = float(self.scale) if np.isfinite(self.scale) else 1.0
        return raw * s


def _min_kw_chpp_set(chiller_ids: list[str]):
    """Phase-wise count parity: n pumps = n chillers ON in the phase, lowest kW."""
    need: dict[str, int] = {}
    for u in chiller_ids:
        ph = str(u).split("-")[0]
        need[ph] = need.get(ph, 0) + 1
    chosen: list[str] = []
    kw = 0.0
    for ph, n in need.items():
        pool = sorted(
            [p for p in CHPP_IDS if p.split("-")[0] == ph],
            key=lambda p: CHPP_KW[p],
        )
        take = pool[:n]
        if len(take) < n:
            return None
        chosen.extend(take)
        kw += sum(CHPP_KW[p] for p in take)
    return (frozenset(chosen), kw)


def dispatch_chpp_for_flow(chiller_ids: list[str], required_lps: float,
                           max_hz: float | None = None):
    """Phase-parity min-kW, then add cheapest pumps until flow fits."""
    hz_max = min(CHPP_HZ_MAX, float(max_hz) if max_hz and max_hz > 0 else CHPP_HZ_MAX)
    req = max(0.0, float(required_lps))
    base = _min_kw_chpp_set(chiller_ids)
    chosen = list(base[0]) if base is not None else []
    unused = sorted(
        [p for p in CHPP_IDS if p not in chosen],
        key=lambda p: (
            0 if p.split("-")[0] in {str(u).split("-")[0] for u in chiller_ids} else 1,
            CHPP_KW[p],
            -CHPP_MAXFLOW[p],
        ),
    )

    def _cap(ids):
        return sum(CHPP_MAXFLOW[p] for p in ids)

    while unused and _cap(chosen) + 1e-9 < req:
        chosen.append(unused.pop(0))
    if not chosen:
        return None
    cap = _cap(chosen)
    hz = CHPP_HZ_MIN if cap <= 0 else min(hz_max, max(CHPP_HZ_MIN, req / cap * hz_max))
    while unused and cap * (hz / hz_max) + 1e-9 < req:
        chosen.append(unused.pop(0))
        cap = _cap(chosen)
        hz = min(hz_max, max(CHPP_HZ_MIN, req / cap * hz_max))
    kw = sum(CHPP_KW[p] * (hz / CHPP_HZ_MAX) ** 3 for p in chosen)
    return {
        "chpp": sorted(chosen),
        "chpp_kw": float(kw),
        "hz": float(hz),
        "cap_lps": float(cap),
    }


def _assignments(bands):
    """All motor-count assignments, one motor first (cheaper) per machine."""
    import itertools
    opts = [range(len(b)) for b in bands]
    return sorted(itertools.product(*opts), key=lambda t: sum(t))


def _band_pick(combo, q, annex, mincap, motors=None):
    """Choose a motor assignment covering q; returns per-machine (lo, hi), or None.

    One-motor bands are tried first (fewer compressors running), which is the
    order the plant itself uses.
    """
    import itertools
    band_sets = _bands_for(list(combo), annex, mincap, motors or MOTORS)
    best = None
    for pick in sorted(itertools.product(*[range(len(b)) for b in band_sets]),
                       key=lambda t: sum(t)):
        segs = [band_sets[i][pick[i]] for i in range(len(combo))]
        lo = sum(x[0] for x in segs)
        hi = sum(x[1] for x in segs)
        if lo - 1e-6 <= q <= hi + 1e-6:
            best = segs
            break
    return best


def _bands_for(combo, annex, mincap, motors):
    """Legal (min, max) load segments per machine, from the motor count.

    A 2-motor chiller runs either on one motor in [min, max/n] or on both in
    [min, max]; the band between them is unreachable because the plant only
    starts the second motor once the first passes ~95% and then equalises.
    """
    out = []
    for c in combo:
        n = int(motors.get(c, 1) or 1)
        lo1 = float(mincap[c])
        hi_tot = float(annex[c])
        if n <= 1:
            out.append(((lo1, hi_tot),))
        else:
            hi1 = hi_tot / n
            out.append(((lo1, hi1), (lo1 * n, hi_tot)))
    return out


def _band_envelope(bands_list):
    """Feasible total-load intervals for a combo, as a union of (lo, hi)."""
    segs = [(0.0, 0.0)]
    for bands in bands_list:
        nxt = []
        for lo, hi in segs:
            for b_lo, b_hi in bands:
                nxt.append((lo + b_lo, hi + b_hi))
        segs = nxt
    segs.sort()
    merged = []
    for lo, hi in segs:
        if merged and lo <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def _in_envelope(q, envelope) -> bool:
    return any(lo - 1e-6 <= q <= hi + 1e-6 for lo, hi in envelope)


MOTORS: dict[str, int] = {}


def _balanced_pow(models: dict, combo: list, q: float, annex: dict, mincap: dict,
                  tci: float | None = None) -> float:
    cap = sum(annex[c] for c in combo)
    total = 0.0
    t = float(tci) if tci is not None else np.nan
    for c in combo:
        qi = q * annex[c] / cap
        if qi < mincap[c] or qi > annex[c]:
            return np.inf
        p = float(models[c].predict([[qi, t]])[0])
        if not np.isfinite(p) or p <= 0:
            return np.inf
        total += p
    return total


def _min_pow(models: dict, combo: list, q: float, annex: dict, mincap: dict,
             tci: float | None = None) -> float:
    """Cheapest kW: every machine at minimum, then follow live marginal kW/kWr.

    A fixed p/q ranking at 85% of nameplate compared different-size machines
    at unrelated absolute loads, then kept that order even when the allocated
    load landed elsewhere. Instead, add a small load block to the unit whose
    *next* block has the lowest dP/dQ, and recompute after every block.
    """
    combo = list(combo)
    t = float(tci) if tci is not None else np.nan
    _bands_on = os.getenv("NP_MPC_BAND_FILTER", "0").strip().lower() \
        not in ("0", "false", "no", "off")
    if _bands_on:
        segs = _band_pick(combo, q, annex, mincap)
        if segs is None:
            return np.inf
    else:
        segs = [(float(mincap[c]), float(annex[c])) for c in combo]
    lo = sum(x[0] for x in segs)
    hi = sum(x[1] for x in segs)
    if not (lo - 1e-6 <= q <= hi + 1e-6):
        return np.inf
    cap_of = {c: segs[i] for i, c in enumerate(combo)}
    loads = {c: float(cap_of[c][0]) for c in combo}
    rem = q - lo
    if not MARGINAL_ALLOC:
        eff = {}
        for c in combo:
            qi = 0.85 * cap_of[c][1]
            p = float(models[c].predict([[qi, t]])[0])
            eff[c] = p / max(qi, 1e-6)
        for c in sorted(combo, key=lambda x: eff[x]):
            add = min(cap_of[c][1] - loads[c], rem)
            if add > 0:
                loads[c] += add
                rem -= add
            if rem <= 1e-9:
                break
    step = max(1.0, float(ALLOC_STEP_KWR))
    while MARGINAL_ALLOC and rem > 1e-9:
        best = None
        for pos, c in enumerate(combo):
            room = cap_of[c][1] - loads[c]
            add = min(step, room, rem)
            if add <= 1e-9:
                continue
            p0 = float(models[c].predict([[loads[c], t]])[0])
            p1 = float(models[c].predict([[loads[c] + add, t]])[0])
            marginal = (p1 - p0) / add
            rec = (marginal, pos, c, add)
            if np.isfinite(marginal) and (best is None or rec[:2] < best[:2]):
                best = rec
        if best is None:
            return np.inf
        _, _, c, add = best
        loads[c] += add
        rem -= add
    if rem > 1e-6:
        return np.inf
    total = 0.0
    for c in combo:
        p = float(models[c].predict([[loads[c], t]])[0])
        if not np.isfinite(p) or p <= 0:
            return np.inf
        total += p
    return total


def score_combo(models, combo, q, annex, mincap, tci=None) -> float:
    return _min_pow(models, list(combo), q, annex, mincap, tci=tci)


class MPCPicker:
    """Stateful NP MPC picker. One instance per integration run."""

    def __init__(
        self,
        horizon: int | None = None,
        margin: float | None = None,
        hysteresis: float | None = None,
        inertia: float | None = None,
        dwell: int | None = None,
        opt=None,
    ):
        self.H = int(horizon if horizon is not None
                     else os.getenv("NP_MPC_HOURS", "6"))
        self.margin = float(margin if margin is not None
                            else os.getenv("NP_MPC_MARGIN", "0.05"))
        self.reserve_weight = max(
            0.0, float(os.getenv("NP_MPC_RESERVE_WEIGHT", "0.25")))
        self.hyst = float(hysteresis if hysteresis is not None
                          else os.getenv("NP_MPC_HYST", "0.05"))
        self.inertia = float(inertia if inertia is not None
                             else os.getenv("NP_MPC_INERTIA", "0.03"))
        self.dwell = int(dwell if dwell is not None
                         else os.getenv("NP_MPC_DWELL", "2"))
        self.grow_slack = float(os.getenv("NP_MPC_GROW_SLACK", "0.10"))
        if os.getenv("NP_MPC_GROW", "1").strip().lower() in (
            "0", "false", "no", "off",
        ):
            self.grow_slack = -1.0
        self.use_pump_kw = os.getenv("NP_MPC_PUMP_KW", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        self.use_flow_filter = os.getenv("NP_MPC_FLOW_FILTER", "0").strip().lower() \
            not in ("0", "false", "no", "off")
        # fixed  = per-chiller CP + CT parity (historical)
        # load   = per-chiller CP + cooling towers staged on load
        self.aux_model = os.getenv("NP_MPC_AUX_MODEL", "fixed").strip().lower()
        self.ct_load_a = float(os.getenv("NP_MPC_CT_A", "0.0365"))
        self.ct_load_b = float(os.getenv("NP_MPC_CT_B", "45.3"))
        # Per-machine loading floor, in kWr. This is NOT the plant constraint -
        # the NDCS minimum (Min. Cooling Capacity, 6,720 kWr for a big machine)
        # is already enforced through `mincap` in score_combo, and both the MPC
        # and the operator satisfy it in 100% of hours. This knob is a
        # MODEL-VALIDITY bound: against the plant meter the p(q) model's bias is
        # +47% below 4,000 kWr/machine and -7..-18% above 8,000, so a floor
        # keeps the optimiser inside the region where the model is trusted.
        # 0 disables it.
        self.min_per_unit = float(os.getenv("NP_MPC_MIN_PER_UNIT_KWR", "0") or 0.0)
        # Dual-motor legal bands. The plant starts the second motor only after
        # the first passes ~95%, so a single machine does jump from its
        # one-motor ceiling to the two-motor floor - but across a COMBO the
        # other machines absorb that step, and restricting the combo envelope
        # to a union of segments over-constrains it (measured: short runs
        # 0 -> 476, switching 1680 -> 2650). Kept for reference, default off.
        self.use_band_filter = os.getenv("NP_MPC_BAND_FILTER", "0").strip().lower() \
            not in ("0", "false", "no", "off")
        # CP/CT staging policy (None -> parity derivation, the old behaviour)
        self.cpct = _cpct_engine()
        # Tower thermal coupling: with a wetbulb forecast each candidate combo
        # is priced at the condenser temperature its own tower staging implies
        # (Step 2), instead of one frozen/measured temperature for all.
        self.tower = _tower_engine()
        if self.cpct is not None:
            cc = self.cpct.ct_count_curve
            kc = self.cpct.ct_kw_curve
            self._ct_cnt_x = np.asarray(cc.get("x") or [], float)
            self._ct_cnt_y = np.asarray(cc.get("y") or [], float)
            self._ct_kw_x = np.asarray(kc.get("x") or [], float)
            self._ct_kw_y = np.asarray(kc.get("y") or [], float)
            self._ct_max = len(self.cpct.ct_order)
        else:
            self._ct_cnt_x = self._ct_cnt_y = np.array([])
            self._ct_kw_x = self._ct_kw_y = np.array([])
            self._ct_max = 0
        self.cp_t = 0
        self.ct_t = 0
        self.cp_start: dict[str, int] = {}
        self.cp_stop: dict[str, int] = {}
        self.ct_start: dict[str, int] = {}
        self.ct_stop: dict[str, int] = {}
        self.prev_cp: list[str] = []
        self.prev_ct: list[str] = []
        # P3 seawater side: finite flow, affinity-law pump power
        self.swp = _swp_model()
        self.swp_cap = self.swp.swp_capacity_lps() if self.swp is not None else 0.0
        if self.swp is not None:
            print(f"[SWP] {self.swp.describe()}")
        self.headroom = CHW_FLOW_HEADROOM

        self.annex = dict(ANNEX)
        self.mincap = dict(MIN_CAP)
        self.motors: dict[str, int] = {u: 1 for u in ANNEX}
        self.maxflow = dict(CHILLER_MAXFLOW)
        excepted = set(EXCEPT)
        if opt is not None:
            self._ingest_opt(opt, excepted)
        self._ingest_ndcs()
        for uid in list(self.annex):
            if uid in EXCEPT:
                self.annex.pop(uid, None)
                self.mincap.pop(uid, None)
                self.maxflow.pop(uid, None)

        self.models = self._build_grids(opt)
        self._median_on = os.getenv("NP_MPC_TABLE_MEDIAN", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        self._median_hist = self._load_table_median() if self._median_on else {}
        self.have = sorted(self.models.keys(), key=lambda u: (self.annex[u], u))
        self._refresh_chpp_kw(opt)
        self._build_catalogue()
        self.prev: tuple[str, ...] = ()
        self.held = 0
        self.combo_since: str | None = None
        self.last_measured_q_kwr: float | None = None
        self.feedback_hold_ratio = float(
            os.getenv("NP_MPC_FEEDBACK_HOLD_RATIO", "0.90")
        )
        self.prev_chpp: list[str] = []
        self.chpp_held = 0
        self.p_hyst = PUMP_HYST
        self.p_dwell = PUMP_DWELL
        # measured-curve CHPP dispatch (None -> legacy phase-parity path)
        self.chpp = _chpp_engine()
        self.pump_t = 0
        self.pump_start: dict[str, int] = {}
        self.pump_stop: dict[str, int] = {}
        # ---- chiller path policy. Default is the SP target-path (a 6h
        # TARGET, then ±1 toward it). NP_MPC_RULES=local is the 2026-08
        # monotone add/drop; legacy is dwell/inertia/hysteresis only.
        self.rules = os.getenv("NP_MPC_RULES", "path").strip().lower()
        self.min_run = int(os.getenv("NP_MPC_MINRUN", "3"))
        self.min_off = int(os.getenv("NP_MPC_MINOFF", str(self.min_run)))
        self.flat_band = float(os.getenv("NP_MPC_FLAT_BAND", "0.02"))
        self.min_slack = float(os.getenv("NP_MPC_MIN_SLACK", "0.25"))
        self.trend_h = int(os.getenv("NP_MPC_TREND_H", "3"))
        self.target_confirm = max(1, int(os.getenv("NP_MPC_TARGET_CONFIRM", "1")))
        self._last_q0 = None
        self._last_flow0 = None
        self._hour0_kw = None
        # Negative disables. Rise is (next hour - this hour) / this hour.
        # Above this, and only if +1 per hour cannot arrive at TARGET
        # by the peak, this hour may add more than one machine.
        self.demand_jump = float(os.getenv("NP_MPC_DEMAND_JUMP", "0.50"))
        self.daily_schedule = os.getenv(
            "NP_MPC_DAILY_SCHEDULE", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self.persist_h0 = os.getenv(
            "NP_MPC_PERSIST_H0", "0"
        ).strip().lower() not in ("0", "false", "no", "off")
        # Where the day's highest / lowest load is measured.
        # Climb runs until that peak hour, then the drop starts.
        self.daily_peak_hours = (10, 17)
        self.daily_trough_hours = (0, 5)
        self._daily_ctx: dict | None = None
        self._daily_day = ""
        self._daily_peak_h: int | None = None
        self._daily_trough_h: int | None = None
        self._daily_leg = ""
        self._daily_scheduled_n_state: int | None = None
        self.hour_t = 0
        self.chiller_start: dict[str, int] = {}
        self.chiller_stop: dict[str, int] = {}
        self.committed: tuple[str, ...] = ()
        self._target_challenger: tuple[str, ...] = ()
        self._target_challenger_n = 0
        print(f"[MPC] rules={self.rules} daily={int(self.daily_schedule)} "
              f"target_confirm={self.target_confirm} "
              f"minrun={self.min_run} minoff={self.min_off} hyst={self.hyst} "
              f"dwell={self.dwell} demand_jump={self.demand_jump}")
        # (combo_idx, q) -> chiller kW; consecutive windows share H-1 slots
        self._score_cache: dict[tuple[int, float], float] = {}
        self._vec_cache: dict = {}
        # raw (unmasked) _vec_score output for the coupled tci path, keyed
        # (q, tk_bucket, tk_sea): the hour_ok mask differs per slot, so the
        # coupled path caches raw rows and masks on retrieval
        self._vec_raw: dict = {}

        # Vectorised scoring layout. The scalar path does 1012 combos x
        # ~3 tiny np.interp calls per (q, tci) - millions of interpreter
        # round-trips per replay, which is why it runs slow at low CPU.
        # Same arithmetic, batched across combos, lives in _vec_score.
        self._ulist = sorted({u for c in self.combos for u in c})
        self._uidx = {u: i for i, u in enumerate(self._ulist)}
        self._ugrids = [self.models[u] for u in self._ulist]
        self._u_lo = np.array([float(self.mincap[u]) for u in self._ulist])
        self._u_hi = np.array([float(self.annex[u]) for u in self._ulist])
        kmax = max(len(c) for c in self.combos)
        C = -np.ones((len(self.combos), kmax), dtype=int)
        for j, c in enumerate(self.combos):
            for k, u in enumerate(c):
                C[j, k] = self._uidx[u]
        self._C = C
        self._csize = (C >= 0).sum(axis=1)
        self._is_bal = np.array(
            [bool(c) and len(c) <= 2
             and all(float(self.annex[u]) >= 10000 for u in c)
             for c in self.combos])
        Cp = np.clip(C, 0, None)
        self._L = np.where(C >= 0, self._u_lo[Cp], 0.0).sum(axis=1)
        self._H = np.where(C >= 0, self._u_hi[Cp], 0.0).sum(axis=1)
        self._trow_cache: dict = {}
        self.cal = None
        try:
            from np_power_cal import PowerCalibrator  # type: ignore
        except Exception:
            try:
                from .np_power_cal import PowerCalibrator  # type: ignore
            except Exception as e:
                print(f"[MPC] power calibrator unavailable ({e}); scale=1.0")
                PowerCalibrator = None  # type: ignore
        if PowerCalibrator is not None:
            self.cal = PowerCalibrator()
            state = os.getenv("NP_POWER_CAL_STATE", "").strip()
            offline = os.getenv("NP_OFFLINE", "").strip().lower() \
                not in ("", "0", "false", "no", "off")
            loaded = self.cal.load(Path(state) if state else None) \
                if state or not offline else False
            label = state or ("disabled-offline" if offline else "default")
            print(f"[MPC] power cal state {label} loaded={loaded}")
            self._apply_cal_scales()

    def _ingest_opt(self, opt, excepted: set[str]) -> None:
        n = len(getattr(opt, "Chiller_ID", []))
        for i in range(n):
            uid = _short_id(opt.Chiller_ID[i])
            if uid in excepted:
                continue
            if uid in EXCEPT:
                continue
            try:
                self.annex[uid] = float(opt.maxCapChiller[i])
                self.mincap[uid] = float(opt.minCapChiller[i])
                self.maxflow[uid] = float(opt.maxFlowChiller[i])
            except Exception:
                pass

    def _ingest_ndcs(self) -> None:
        bounds = load_ndcs_bounds()
        self.ndcs_bounds = bounds
        for uid, b in bounds.items():
            if uid in EXCEPT:
                continue
            self.annex[uid] = float(b["annex"])
            self.maxflow[uid] = float(b["maxflow"])
            if "mincap" in b:
                self.mincap[uid] = float(b["mincap"])
            MOTORS[uid] = int(b.get("motors", 1) or 1)
            self.motors[uid] = MOTORS[uid]
            # Dual-motor large chillers operate steadily down to ~27.5% on 1 motor
            # (e.g. 2-5 runs 115h/mo below 6720 kW down to 4859 kW in Oct 2026).
            if self.motors[uid] >= 2 and uid in self.mincap:
                self.mincap[uid] = min(self.mincap[uid], self.annex[uid] * 0.275)

    def _build_grids(self, opt) -> dict:
        models = {}
        gbm_on = os.getenv("NP_MPC_GBM_POWER", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        gbm_units = {}
        if gbm_on:
            gbm_path = Path(__file__).resolve().parent / "np_chiller_gbm_power_bundle.joblib"
            if gbm_path.is_file():
                try:
                    import joblib
                    gbm_units = joblib.load(gbm_path).get("units", {})
                except Exception as exc:
                    print(f"[MPC] gbm power bundle load failed ({exc})")
        qopt_on = os.getenv("NP_MPC_QOPT_POWER", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        for uid in self.annex:
            if uid in EXCEPT:
                continue
            lo = float(self.mincap.get(uid, self.annex[uid] * MIN_FRAC))
            hi = float(self.annex[uid])
            if hi <= lo:
                continue
            q = np.linspace(lo, hi, GRID_N)
            src = "cop5.5"
            P = None
            T = None
            if uid in gbm_units:
                try:
                    from scipy.interpolate import RegularGridInterpolator
                    u_m = gbm_units[uid]
                    levels = np.asarray(
                        TCI_LEVELS_SEA if uid in SEA else TCI_LEVELS_TOWER,
                        dtype=float,
                    )
                    te_med = float(u_m.get("tchws_median", 5.5))
                    g_axes = (u_m["grid_tchws"], u_m["grid_tcws"], u_m["grid_q"])
                    T_grid, Q_grid = np.meshgrid(levels, q, indexing="ij")
                    pts = np.column_stack([
                        np.full(T_grid.size, te_med, dtype=float),
                        T_grid.ravel(),
                        Q_grid.ravel(),
                    ])
                    if "grid_p3d_1m" in u_m and "grid_p3d_2m" in u_m:
                        i1 = RegularGridInterpolator(g_axes, u_m["grid_p3d_1m"], bounds_error=False, fill_value=None)
                        i2 = RegularGridInterpolator(g_axes, u_m["grid_p3d_2m"], bounds_error=False, fill_value=None)
                        p1 = i1(pts).reshape(len(levels), len(q))
                        p2 = i2(pts).reshape(len(levels), len(q))
                        P = np.where(q[None, :] <= 0.50 * hi, p1, p2)
                    else:
                        ip = RegularGridInterpolator(g_axes, u_m["grid_p3d"], bounds_error=False, fill_value=None)
                        P = ip(pts).reshape(len(levels), len(q))
                    # Leave the GBM surface alone above 60% of nameplate.
                    # That band is observed (2-5 has thousands of hours). Copying
                    # the 40-60% slope onto it lifted 2-5 above its power meter.
                    # ChillerGrid's convex projection still removes flat leaves
                    # for the dispatcher without raising the curve's own level.
                    T = levels
                    src = "gbm-3d"
                except Exception as exc:
                    print(f"[MPC] gbm-3d grid failed for {uid} ({exc}); fallback")
            if P is None and opt is not None:
                P, T, src = self._predict_opt_grid(opt, uid, q)
            if P is None and qopt_on and uid in QOPT_POWER:
                levels = np.asarray(
                    TCI_LEVELS_SEA if uid in SEA else TCI_LEVELS_TOWER,
                    dtype=float,
                )
                b0, b1, b2, b3 = QOPT_POWER[uid]
                x = q / hi
                tn = np.clip((levels - 16.0) / 18.0, 0.0, 1.0)
                P = b0 + b1 * x[None, :] + b2 * x[None, :] ** 2 \
                    + b3 * x[None, :] * tn[:, None]
                T = levels
                src = "qopt-nnls"
            if P is None:
                P = (q / COP_FALLBACK)[None, :]
                T = np.array([30.0])
                src = "cop5.5"
            if src != "lgb":
                print(f"[MPC] power grid {uid}: {src}")
            models[uid] = ChillerGrid(
                q, np.clip(P, 0, None), T, convex=(uid != "1-1"),
            )
            # Flat leaves: load rises, power does not. Meter line on that band.
            # q0, q1, kW at q0, kW per kWr. Hourly meters, slope > 0, n >= 200.
            leaf = {
                "1-2": (1344.0, 2361.0, 294.0, 0.0895),
                "2-2": (2688.0, 5036.0, 543.6, 0.2531),
                "2-4": (2688.0, 3471.0, 525.0, 0.0340),
            }.get(uid)
            if leaf is not None:
                models[uid].stamp_meter_leaf(*leaf)
            # 1-1: the tree already rises through 60-80%. Extend that slope
            # past the flat 90-100% leaf. Do not convex-average it backward.
            if uid == "1-1":
                models[uid].extend_from_segment(0.60 * 4395.0, 0.80 * 4395.0)
            # 1-2 and 2-2: meter slope of the 60-80% band, continued to the top.
            if uid == "1-2":
                models[uid].extend_slope(0.60 * 4395.0, 0.192)
            if uid == "2-2":
                models[uid].extend_slope(0.60 * 8792.0, 0.1308)
            # 1-3 and 1-4: the tree cannot see a 40 kW rise. Use the meter line.
            if uid == "1-3":
                models[uid].stamp_segment(840.0, 1120.0, 107.7, 0.1533)
            if uid == "1-4":
                models[uid].stamp_segment(840.0, 1120.0, 107.0, 0.1049)
            # 2-6 sits about 8% low on the upper three quarters of its
            # post-maintenance hours. 2-7 is low only above 9 MW.
            if uid == "2-6":
                models[uid].multiply(1.090)
            if uid == "2-7":
                models[uid].add_above(9000.0, 280.0)
            models[uid]._p_base = models[uid]._p.copy()
        return models

    def _predict_opt_grid(self, opt, uid: str, q: np.ndarray):
        """p(q, tci) over the condenser-temperature levels.

        Returns (P, tci_levels, src) with P shape (n_levels, len(q)). A level
        that lands in one LGB leaf (flat) is replaced by the nearest sane
        level; if no level is sane the next model candidate is tried.
        """
        idx = None
        for i, raw in enumerate(opt.Chiller_ID):
            if _short_id(raw) == uid:
                idx = i
                break
        if idx is None:
            return None, None, "cop5.5"
        levels = np.asarray(
            TCI_LEVELS_SEA if uid in SEA else TCI_LEVELS_TOWER, dtype=float)
        flow = _cond_flow(uid)
        for cand, src in ((getattr(opt, "chillerPowerModel", None), "lgb"),
                          (getattr(opt, "chillerPowerModel2", None), "linreg")):
            if cand is None or idx >= len(cand):
                continue
            rows, sane = [], []
            for t in levels:
                p = _predict_t(cand[idx], q, float(t), flow)
                rows.append(p)
                sane.append(p is not None and _grid_sane(q, p))
            if not any(sane):
                continue
            good = [i for i, ok in enumerate(sane) if ok]
            for i, ok in enumerate(sane):
                if not ok:
                    near = min(good, key=lambda g: abs(g - i))
                    rows[i] = rows[near]
            P = np.asarray(rows)
            # Physics: at fixed load, power cannot drop as the condenser
            # inlet gets warmer. LGB leaf noise still dips (2-5 at 28C).
            # PAV is the L2-closest increasing curve; accumulate() is not,
            # it cloned the 25C peak across 28-31C and over-priced July.
            P = _isotonic_along_t(P)
            return P, levels, src
        return None, None, "cop5.5"

    def _refresh_chpp_kw(self, opt) -> None:
        """Overwrite catalogue kW from production Hz→kW curves at 42 Hz when present."""
        if opt is None:
            return
        ids = None
        for name in ("CHPP_ID", "chpp_id", "CWP_ID"):
            raw = getattr(opt, name, None)
            if raw is None:
                continue
            try:
                seq = list(raw)
            except TypeError:
                continue
            if seq:
                ids = seq
                break
        if not ids:
            return
        curves = list(getattr(opt, "chillerwater_freToPowModel", None) or [])
        hz = 42.0
        for i, pid in enumerate(ids):
            uid = _short_id(pid)
            if uid not in CHPP_KW or i >= len(curves):
                continue
            try:
                kw = float(np.poly1d(curves[i])(hz))
                if kw > 0:
                    CHPP_KW[uid] = kw
            except Exception:
                pass

    def _build_catalogue(self) -> None:
        combos = []
        nmax = min(MAX_COMBO_SIZE, len(self.have))
        for n in range(1, nmax + 1):
            combos.extend(itertools.combinations(self.have, n))
        self.combos = combos
        self.sets = [frozenset(c) for c in combos]
        self.caps = np.array([sum(self.annex[u] for u in c) for c in combos])
        self.mns = np.array([sum(self.mincap[u] for u in c) for c in combos])
        self.aux = np.array([sum(_aux_kw(u) for u in c) for c in combos])
        # CP + CT only: the CHPP part is replaced by the measured dispatch
        self.cpct_aux = np.array([sum(_aux_kw(u) - AUX_CHPP for u in c) for c in combos])
        # CP only: with the load-based tower term the pairs are priced separately
        self.cp_aux = np.array([AUX_CP * len(c) for c in combos])
        # tower-cooled machines per combo: the CP staging driver
        self.n_tower = np.array([sum(1 for u in c if u not in SEA) for c in combos])
        # tower-cooled nameplate per combo: the tower loop only carries the
        # tower machines' heat; seawater machines reject overboard
        self._cap_tower = np.array(
            [sum(self.annex[u] for u in c if u not in SEA) for c in combos])
        self.n_units = np.array([len(c) for c in combos], dtype=float)
        # dual-motor legal bands: a 2-motor machine cannot sit between the
        # one-motor and two-motor ranges
        self.bands = [_bands_for(c, self.annex, self.mincap, self.motors)
                      for c in combos]
        self.envelope = [_band_envelope(b) for b in self.bands]
        self.gapped = np.array([len(e) > 1 for e in self.envelope])
        # CP is sized on condenser-water flow, not one pump per chiller: a big
        # chiller needs ~1006 L/s while one CP passes ~503 L/s.
        if self.cpct is not None:
            self.cp_demand = np.array([self.cpct.cp_demand(c) for c in combos])
            self.cp_kw_arr = np.array([
                self.cpct.cp_kw_for(self.cpct.cp_for_flow(d)) for d in self.cp_demand])
        else:
            self.cp_demand = np.zeros(len(combos))
            self.cp_kw_arr = np.array([AUX_CP * len(c) for c in combos])
        # seawater condenser flow each combo needs from Plant 3
        if self.swp is not None:
            self.sea_flow = np.array([self.swp.sea_demand(c) for c in combos])
            # SWP power depends on the combo only (the P3 supply cap is fixed),
            # so price it once here instead of 6x per hour. Measured at 43% of
            # total replay time when evaluated inside _window_cost_feas.
            self.swp_kw_arr = np.array([
                self.swp.swp_power_kw(float(f), self.swp_cap)
                if f > 0 else 0.0 for f in self.sea_flow])
            self.swp_kw_arr[~np.isfinite(self.swp_kw_arr)] = np.inf
        else:
            self.sea_flow = np.zeros(len(combos))
            self.swp_kw_arr = np.zeros(len(combos))
        # condenser-side cost that depends on the combo only, so it is hoisted
        # out of the per-slot loop entirely (CP pumps + seawater pumps)
        self.combo_aux = np.asarray(self.cp_kw_arr, dtype=float) + \
            np.asarray(self.swp_kw_arr, dtype=float)
        # Hourly CP/SWP price. Nameplate L/s is not used.
        # Tower loop: 5.6 kW and 112.4 L/s per MW of the tower machines' cooling.
        # Seawater: 108.9 L/s per MW, then the (Hz/50)^3 curve.
        self._tower_share = self._cap_tower / np.maximum(self.caps, 1e-6)
        tower_cp = ["1-1", "1-2", "1-3", "1-4", "2-2", "2-4", "2-5", "2-6"]
        weights = np.zeros((len(combos), len(tower_cp)))
        for j, combo in enumerate(combos):
            cap = float(self.caps[j])
            if cap <= 0:
                continue
            members = set(combo)
            for k, uid in enumerate(tower_cp):
                if uid in members:
                    weights[j, k] = float(self.annex.get(uid, 0.0)) / cap
        self._cp_units = tower_cp
        self._cp_w = weights
        self.flow_caps = np.array(
            [sum(self.maxflow[u] for u in c) * self.headroom for c in combos]
        )
        self.idx_of = {c: j for j, c in enumerate(combos)}

        self.pump_kw = np.full(len(combos), np.nan)
        self.chpp_kw_arr = np.full(len(combos), np.nan)
        self.pump_rec: list[frozenset | None] = []
        self.pump_idx_of: dict[frozenset, int] = {}
        for j, c in enumerate(combos):
            chpp = _min_kw_chpp_set(list(c))
            if chpp is None:
                self.pump_rec.append(None)
            else:
                extra = sum(_aux_kw(u) - AUX_CHPP for u in c)  # CP+CT on top of CHPP
                self.chpp_kw_arr[j] = chpp[1]
                self.pump_kw[j] = chpp[1] + extra
                self.pump_rec.append(chpp[0])
            self.pump_idx_of[frozenset(c)] = j

    def _trow(self, uid: str, tk: float | None) -> np.ndarray:
        """p over the q grid at condenser inlet tk (mid level if None)."""
        key = (uid, tk)
        row = self._trow_cache.get(key)
        g = self.models[uid]
        if row is None:
            if len(g._t) == 1 or tk is None or not np.isfinite(tk):
                row = g._p[len(g._t) // 2].copy()
            else:
                t = float(np.clip(tk, g._t[0], g._t[-1]))
                i = int(np.clip(np.searchsorted(g._t, t) - 1, 0, len(g._t) - 2))
                w = (t - g._t[i]) / (g._t[i + 1] - g._t[i])
                row = g._p[i] * (1.0 - w) + g._p[i + 1] * w
            self._trow_cache[key] = row
        s = float(getattr(g, "scale", 1.0) or 1.0)
        return row * s

    def _vec_score(self, q: float, tk: float | None,
                   tk_sea: float | None = None) -> np.ndarray:
        """Chiller kW for every combo at one (q, tci).

        Exact same blockwise marginal allocation as score_combo, batched
        across combos. ``tk_sea`` prices seawater-cooled units at their own
        inlet temperature when tower-loop and seawater temperatures differ.
        """
        out = np.full(len(self.combos), np.inf)
        feas = (q >= self._L - 1e-6) & (q <= self._H + 1e-6)
        if not feas.any():
            return out
        rows = [self._trow(u, tk_sea if (tk_sea is not None and u in SEA) else tk)
                for u in self._ulist]
        if not MARGINAL_ALLOC:
            eff_q = 0.85 * self._u_hi
            eff = np.array([
                np.interp(e, self._ugrids[i]._g, rows[i])
                for i, e in enumerate(eff_q)
            ]) / np.maximum(eff_q, 1e-6)
            sel = np.where(feas)[0]
            for k in np.unique(self._csize[sel]) if len(sel) else ():
                sk = sel[self._csize[sel] == k]
                Ck = self._C[sk][:, :k]
                lo = self._u_lo[Ck]
                hi = self._u_hi[Ck]
                order = np.argsort(eff[Ck], axis=1, kind="stable")
                lo_s = np.take_along_axis(lo, order, 1)
                span_s = np.take_along_axis(hi - lo, order, 1)
                rem = np.full(len(sk), float(q)) - lo_s.sum(axis=1)
                loads_s = lo_s.copy()
                for j in range(k):
                    take = np.clip(rem, 0.0, span_s[:, j])
                    loads_s[:, j] += take
                    rem -= take
                loads = np.empty_like(loads_s)
                np.put_along_axis(loads, order, loads_s, axis=1)
                cost = np.zeros(len(sk))
                good = np.ones(len(sk), dtype=bool)
                for u_i, g in enumerate(self._ugrids):
                    m = Ck == u_i
                    if not m.any():
                        continue
                    p = np.interp(loads[m], g._g, rows[u_i])
                    ridx = np.where(m.any(axis=1))[0]
                    np.add.at(cost, ridx, p)
                    bad = ~(np.isfinite(p) & (p > 0))
                    if bad.any():
                        good[ridx[bad]] = False
                out[sk] = np.where(good, cost, np.inf)
            return out
        prow = np.asarray(rows, dtype=float)

        def interp_load(load, units):
            """Fast interpolation; every ChillerGrid is uniform lo..hi."""
            ulo = self._u_lo[units]
            uhi = self._u_hi[units]
            z = np.clip((load - ulo) / np.maximum(uhi - ulo, 1e-9), 0.0, 1.0)
            z *= (GRID_N - 1)
            i0 = np.floor(z).astype(int)
            i1 = np.minimum(i0 + 1, GRID_N - 1)
            w = z - i0
            return prow[units, i0] * (1.0 - w) + prow[units, i1] * w

        sel = np.where(feas)[0]
        for k in np.unique(self._csize[sel]) if len(sel) else ():
            sk = sel[self._csize[sel] == k]
            Ck = self._C[sk][:, :k]
            lo = self._u_lo[Ck]
            hi = self._u_hi[Ck]
            loads = lo.copy()
            rem = np.full(len(sk), float(q)) - lo.sum(axis=1)
            step = max(1.0, float(ALLOC_STEP_KWR))
            row_idx = np.arange(len(sk))
            while np.any(rem > 1e-9):
                room = np.maximum(hi - loads, 0.0)
                take = np.minimum(np.minimum(room, step), rem[:, None])
                p0 = interp_load(loads, Ck)
                p1 = interp_load(loads + take, Ck)
                marginal = np.divide(
                    p1 - p0, take,
                    out=np.full_like(take, np.inf),
                    where=take > 1e-9,
                )
                best = np.argmin(marginal, axis=1)
                chosen = take[row_idx, best]
                stuck = (rem > 1e-9) & (chosen <= 1e-9)
                if np.any(stuck):
                    rem[stuck] = np.inf
                    break
                loads[row_idx, best] += chosen
                rem -= chosen
            p = interp_load(loads, Ck)
            good = np.isfinite(p).all(axis=1) & (p > 0).all(axis=1) \
                & np.isfinite(rem) & (rem <= 1e-6)
            out[sk] = np.where(good, p.sum(axis=1), np.inf)
        return out

    def _window_cost_feas(self, q_window, flow_window=None, tci_window=None,
                          wb_window=None, sea_window=None, capacity_q0=None,
                          capacity_flow0=None):
        slots: list[tuple[float, float | None, float | None,
                          float | None, float | None]] = []
        flows = list(flow_window or [])
        tcis = list(tci_window or [])
        wbs = list(wb_window or [])
        seas = list(sea_window or [])

        def _temp(xs, i):
            if i >= len(xs):
                return None
            try:
                v = float(xs[i])
            except (TypeError, ValueError):
                return None
            if np.isfinite(v) and 0 < v < 60:
                return round(v * 2) / 2
            return None

        for i, raw in enumerate(list(q_window)[: self.H]):
            if raw is None or not np.isfinite(raw) or float(raw) <= 0:
                continue
            fl = None
            if i < len(flows):
                try:
                    fv = float(flows[i])
                except (TypeError, ValueError):
                    fv = float("nan")
                if np.isfinite(fv) and fv > 0:
                    fl = fv
            slots.append((float(raw), fl, _temp(tcis, i), _temp(wbs, i),
                          _temp(seas, i)))
        n_c = len(self.combos)
        if not slots:
            return np.zeros(n_c, dtype=bool), np.full(n_c, np.inf)
        # A drop lets the future trough veto an oversized combo. A climb
        # stays on the current hour; opening early for a >50% next-hour
        # step is decided in candidates(), not by vetoing the low hour.
        q_vals = [s[0] for s in slots]
        i_min = int(np.argmin(q_vals))
        falling = i_min > 0 and q_vals[i_min] < q_vals[0]
        feas = np.ones(n_c, dtype=bool)
        cost = np.zeros(n_c)
        n_ok = np.zeros(n_c, dtype=int)
        _bands_on = os.getenv("NP_MPC_BAND_FILTER", "0").strip().lower() \
            not in ("0", "false", "no", "off")
        _vec_on = os.getenv("NP_MPC_VEC", "1").strip().lower() \
            not in ("0", "false", "no", "off")
        # Coupled mode needs the tower model, the CT staging curves and the
        # vectorised scorer (the scalar path has no per-unit tci split).
        couple = (self.tower is not None and self.cpct is not None
                  and len(self._ct_cnt_x) >= 2 and _vec_on and not _bands_on)
        for i, (q, fl, tk, wb, sea) in enumerate(slots):
            # Hard feasibility answers one question only: can the combo carry
            # the forecast load? Reserve margin is a planning signal handled
            # by _survives; it must not erase an otherwise legal efficient
            # combo from the candidate set.
            # Hour-0 uses the point forecast, not q+p99. The safety pad
            # was a second gate that forced 1-x patches at 05:00.
            cap_ok = q <= self.caps + 1e-6
            min_ok = self.mns <= q + 1e-6
            # A drop enforces min-load only on the future trough. A climb
            # does not force the peak onto this hour; that decision is the
            # next-hour jump in candidates().
            if falling and i != i_min:
                hour_ok = cap_ok
            else:
                hour_ok = cap_ok & min_ok
            if self.use_band_filter:
                hour_ok = hour_ok & np.array(
                    [_in_envelope(q, e) for e in self.envelope])
            flow_req = fl if fl is not None else q / (_K_COOL * _DT_NOM)
            flow_gate = flow_req
            if self.use_flow_filter:
                hour_ok = hour_ok & (self.flow_caps >= flow_gate)
            # MODEL-VALIDITY floor, not a plant limit. The NDCS per-chiller
            # minimum is enforced separately through `mincap` inside
            # score_combo and is satisfied 100% of the time by both the MPC and
            # the operator. This one bounds the optimiser to the per-machine
            # load range where p(q) was checked against the meter.
            if self.min_per_unit > 0 and not (falling and i != i_min):
                hour_ok = hour_ok & (self.n_units <= q / self.min_per_unit)
            # Pumps sit on a common header, so their power depends on the
            # slot flow only — not on which chillers run. With the measured
            # curves we can price the real dispatch once per slot.
            slot_pump = None
            if self.chpp is not None and self.use_pump_kw:
                slot_pump = self.chpp.min_kw_for_flow(float(flow_req))
                if not np.isfinite(slot_pump):
                    slot_pump = None
            # Cooling towers are staged on heat rejection, so their power is a
            # function of the slot's load and identical for every candidate
            # combo in that slot.
            slot_ct = None
            if self.aux_model == "load":
                slot_ct = max(0.0, self.ct_load_a * q + self.ct_load_b)
            # fan-law (default) or operator count curve: same n for every
            # tower-cooled combo in the slot
            slot_ct_policy = None
            nct_slot = 0
            if self.cpct is not None:
                nct_slot = self.cpct.ct_target(q)
                slot_ct_policy = self.cpct.ct_kw_for(nct_slot, q)
            # Seawater from Plant 3 is finite: a combo needing more than the
            # supply is infeasible, and its share of the SWP power is charged.
            slot_swp = None
            if self.swp is not None and self.swp_cap > 0:
                sea_lps = 108.9 * (q * (1.0 - self._tower_share)) / 1000.0
                slot_swp = sea_lps <= self.swp_cap + 1e-6
            # ---- vectorised combo pass ----------------------------------
            # p[j, q] memoised as one array per q: the previous form did 1012
            # dict lookups per slot, which was the bulk of the replay cost.
            ct_kw_j = None
            if couple and tk is None and wb is not None:
                # Step 2 coupling: each combo is priced at the condenser
                # temperature its OWN tower staging implies. Combos bucket by
                # rounded tci, one _vec_score per bucket, so the pick sees the
                # "more towers -> colder water -> less chiller kW" trade-off.
                nct = np.where(self.n_tower > 0, float(nct_slot), 0.0)
                share = self._cap_tower / np.maximum(self.caps, 1e-6)
                heat_j = (q + q / COP_FALLBACK) * share
                tci_j = self.tower.tci(nct, heat_j, wb)
                tk_arr = np.round(tci_j * 2) / 2
                tk_arr = np.where(np.isfinite(tk_arr), tk_arr,
                                  sea if sea is not None else np.nan)
                ckw = (self.cpct.ct_kw_for(nct_slot, q)
                       if nct_slot > 0 else 0.0)
                ct_kw_j = np.where(nct > 0, ckw, 0.0)
                vec = np.full(n_c, np.inf)
                for tk_b in np.unique(tk_arr[hour_ok & np.isfinite(tk_arr)]):
                    vb = self._vec_raw.get((q, tk_b, sea))
                    if vb is None:
                        if len(self._vec_raw) > 20000:
                            self._vec_raw.clear()
                        vb = self._vec_score(q, float(tk_b), sea)
                        self._vec_raw[(q, tk_b, sea)] = vb
                    sel_b = hour_ok & (tk_arr == tk_b)
                    vec[sel_b] = vb[sel_b]
            else:
                raw_vector = _vec_on and not _bands_on
                cache_key = (q, tk) if raw_vector else (q, tk, fl)
                vec = self._vec_cache.get(cache_key)
                if vec is None:
                    if len(self._vec_cache) > 20000:
                        self._vec_cache.clear()
                    if raw_vector:
                        vec = self._vec_score(q, tk)
                    else:
                        vec = np.full(n_c, np.inf)
                        for jj, combo in enumerate(self.combos):
                            if hour_ok[jj]:
                                pp = self._score_cache.get((jj, q, tk))
                                if pp is None:
                                    if len(self._score_cache) > 1_500_000:
                                        self._score_cache.clear()
                                    pp = score_combo(self.models, list(combo), q,
                                                     self.annex, self.mincap, tci=tk)
                                    self._score_cache[(jj, q, tk)] = pp
                                vec[jj] = pp
                    self._vec_cache[cache_key] = vec
            okj = hour_ok & np.isfinite(vec)
            if slot_swp is not None:
                okj = okj & slot_swp
            if falling and i == i_min and not (feas & okj).any():
                # Nothing covers the high hours and the trough. Stay with
                # what can carry the high hours, and prefer the smallest
                # minimum load so the path starts shutting down.
                cost += np.maximum(self.mns - q, 0.0)
                continue
            if not okj.any():
                if i == 0:
                    feas[:] = False
                continue
            # CHPP, CT, CP and SWP are fixed by this hour's flow and load.
            # They are the same for every chiller combination, so they must
            # not change which combination wins. Condenser-pump kW follows
            # each pump's own frequency, not the chiller names.
            base = 0.0 if slot_pump is None else float(slot_pump)
            if slot_ct_policy is not None:
                base += float(slot_ct_policy)
            elif slot_ct is not None:
                base += float(slot_ct)
            cextra = 0.0
            slot_cost = vec + base + cextra
            q_reserve = q * (1.0 + self.margin)
            shortfall = np.maximum(q_reserve - self.caps, 0.0)
            reserve_mult = 1.0 + self.reserve_weight * shortfall / max(q_reserve, 1e-6)
            cost[okj] += slot_cost[okj] * reserve_mult[okj]
            n_ok[okj] += 1
            if i == 0 or (falling and i == i_min):
                feas &= okj
        feas &= n_ok > 0
        cost = np.where(feas, cost / np.maximum(n_ok, 1), np.inf)
        # Quantise to 1e-6 kW (1 mW). Twin size-classes produce exact ties,
        # and a 1e-16 summation-order difference between the scalar and
        # vectorised scorers would otherwise flip argmin and send the
        # path-dependent state machine down a different trajectory.
        cost = np.where(np.isfinite(cost), np.round(cost, 6), cost)
        return feas, cost

    def _grow_from_prev(self, valid, cost, prev_set, feas):
        """Cheapest feasible superset of prev, fewest added units first.

        Only when prev itself is illegal. Slack vs the unconstrained
        cheapest is applied by the caller — grow is a preference, not a must.
        """
        if self.grow_slack < 0 or not prev_set:
            return None
        pj = self.idx_of.get(self.prev)
        if pj is not None and feas[pj]:
            return None
        best = None
        rest = self._resting_units()
        for j in valid:
            s = self.sets[j]
            if not prev_set <= s:
                continue
            if s - prev_set & rest:
                continue
            n_add = len(s) - len(prev_set)
            if n_add <= 0:
                continue
            rec = (n_add, float(cost[j]), int(j))
            if best is None or rec[:2] < best[:2]:
                best = rec
        return None if best is None else best[2]

    # ------------------------------------------------------------------ path policy
    def _j_of(self, fs) -> int | None:
        return self.pump_idx_of.get(frozenset(fs))

    def _fresh_units(self) -> set[str]:
        """Units still inside their minimum-run lock (cannot be dropped)."""
        if self.min_run <= 0:
            return set()
        t = self.hour_t
        return {u for u, ts in self.chiller_start.items()
                if t - ts < self.min_run}

    def _resting_units(self) -> set[str]:
        """Units still inside their minimum-off lock (cannot be re-added)."""
        if self.min_off <= 0:
            return set()
        t = self.hour_t
        return {u for u, ts in self.chiller_stop.items()
                if u not in self.prev and t - ts < self.min_off}

    def _adds_resting(self, prev_set, new_set) -> bool:
        return bool((new_set - prev_set) & self._resting_units())

    def _adopt_target(self, combo: tuple[str, ...], reason: str, info) -> int:
        self.committed = combo
        self._target_challenger = ()
        self._target_challenger_n = 0
        info["target_keep"] = reason
        return int(self.idx_of[combo])

    def _cover_pool(self, qs, flows, i: int):
        q = float(qs[i])
        fl = float(flows[i])
        return [j for j in range(len(self.combos)) if self._covers_need(j, q, fl)]

    @staticmethod
    def _clock_hour(now) -> int | None:
        if now is None:
            return None
        try:
            return int(now.hour)
        except (AttributeError, TypeError, ValueError):
            try:
                return int(str(now)[11:13])
            except (TypeError, ValueError):
                return None

    @staticmethod
    def _clock_day(now) -> str:
        return "" if now is None else str(now)[:10]

    @staticmethod
    def _daily_values(values) -> np.ndarray | None:
        if values is None:
            return None
        if isinstance(values, dict):
            arr = np.asarray([values.get(h, np.nan) for h in range(24)], float)
        else:
            try:
                arr = np.asarray(list(values), float)
            except (TypeError, ValueError):
                return None
        if arr.size != 24:
            return None
        ok = np.isfinite(arr) & (arr > 0)
        if ok.sum() < 18:
            return None
        if not ok.all():
            x = np.arange(24)
            arr[~ok] = np.interp(x[~ok], x[ok], arr[ok])
        return arr

    @staticmethod
    def _smooth_daily(arr: np.ndarray) -> np.ndarray:
        return np.asarray([
            float(np.median([arr[(h - 1) % 24], arr[h], arr[(h + 1) % 24]]))
            for h in range(24)
        ])

    def _banned(self) -> set[str]:
        return {str(u).strip() for u in getattr(self, "risk_excluded", ()) if str(u).strip()}

    def _split_cooling(self, combo_ids: list[str], q_kw: float) -> tuple[float, float]:
        """Split plant cooling into tower-loop and seawater-loop by nameplate."""
        tower = [u for u in combo_ids if u not in SEA]
        sea = [u for u in combo_ids if u in SEA]
        cap_t = sum(float(self.annex.get(u, 0.0)) for u in tower)
        cap_s = sum(float(self.annex.get(u, 0.0)) for u in sea)
        tot = cap_t + cap_s
        if tot <= 0 or not np.isfinite(q_kw) or q_kw <= 0:
            return 0.0, 0.0
        q_t = float(q_kw) * cap_t / tot
        return q_t, float(q_kw) - q_t

    def _tower_flow_lps(self, combo_ids: list[str], q_kw: float) -> float:
        from np_cpct_dispatch import tower_flow_from_cooling
        q_t, _ = self._split_cooling(combo_ids, q_kw)
        return tower_flow_from_cooling(q_t)

    def _cp_kw_from_features(self, rows: np.ndarray) -> np.ndarray:
        bundle = getattr(self, "_cp_bundle", None)
        if bundle is None:
            path = Path(__file__).resolve().parent / "np_cp_power.joblib"
            try:
                import joblib
                self._cp_bundle = joblib.load(path)
            except Exception:
                self._cp_bundle = False
            bundle = self._cp_bundle
        if not bundle:
            tower = np.asarray(rows, dtype=float).sum(axis=1)
            return 5.6 * tower / 1000.0
        pred = bundle["model"].predict(np.asarray(rows, dtype=float))
        return np.clip(pred, 0, None)

    def _cp_kw(self, combo_ids: list[str], q_kw: float) -> float:
        cap = sum(float(self.annex.get(u, 0.0)) for u in combo_ids)
        row = []
        members = set(combo_ids)
        for uid in self._cp_units:
            if uid in members and cap > 0:
                row.append(float(q_kw) * float(self.annex.get(uid, 0.0)) / cap)
            else:
                row.append(0.0)
        return float(self._cp_kw_from_features(np.array([row]))[0])

    def _condenser_aux(self, q: float) -> np.ndarray:
        """CP + SWP kW for every catalogue combo at plant cooling q.

        Tower: 5.6 kW per MW. Seawater: 108.9 L/s per MW into the Hz^3 table.
        """
        from np_swp_model import swp_power_array
        q = float(q)
        share = self._tower_share
        q_t = q * share
        q_s = q * (1.0 - share)
        cp = self._cp_kw_from_features(self._cp_w * q)
        cp = np.where(q_t > 1.0, cp, 0.0)
        lps = 108.9 * q_s / 1000.0
        cap = float(self.swp_cap) if self.swp is not None else 0.0
        sw = swp_power_array(lps, cap) if self.swp is not None else np.zeros_like(lps)
        sw = np.where(q_s > 1.0, sw, 0.0)
        return cp + sw

    def _dest_energy(self, q: float) -> np.ndarray:
        tk = getattr(self, "_cur_tci", None)
        if tk is None:
            tk = getattr(self, "_risk_tcws", None)
        if tk is not None:
            try:
                tk = round(float(tk) * 2) / 2
            except (TypeError, ValueError):
                tk = None
            if tk is not None and not np.isfinite(tk):
                tk = None
        tk_sea = getattr(self, "_cur_sea", None)
        if tk_sea is not None:
            try:
                tk_sea = round(float(tk_sea) * 2) / 2
            except (TypeError, ValueError):
                tk_sea = None
            if tk_sea is not None and not np.isfinite(tk_sea):
                tk_sea = None
        vec = self._vec_score(float(q), tk, tk_sea)
        ct = 0.0
        if self.cpct is not None:
            nct = self.cpct.ct_target(float(q))
            if nct > 0:
                ct = float(self.cpct.ct_kw_for(nct, float(q)))
        chpp = np.nan_to_num(self.chpp_kw_arr, nan=0.0) if self.use_pump_kw else 0.0
        return vec + self._condenser_aux(float(q)) + chpp + np.where(self.n_tower > 0, ct, 0.0)

    def _anchor_index(self, q: float, flow: float) -> int | None:
        banned = self._banned()
        de = self._dest_energy(float(q))
        hits = [
            j for j in range(len(self.combos))
            if self.sets[j].isdisjoint(banned)
            and self._covers_need(j, q, flow)
            and np.isfinite(de[j])
        ]
        if not hits:
            hits = [
                j for j in range(len(self.combos))
                if self.sets[j].isdisjoint(banned)
                and self._covers_need(j, q, flow)
            ]
        if not hits:
            return None
        return min(
            hits,
            key=lambda j: (
                float(de[j]) if np.isfinite(de[j]) else float("inf"),
                len(self.sets[j]),
                float(self.caps[j]),
                int(j),
            ),
        )

    def _prepare_daily_context(
        self, now, q_template, flow_template, qs, flow_window,
    ) -> dict | None:
        """One causal trough/peak plan; rolling h1..h6 only corrects its shape."""
        if not self.daily_schedule:
            return None
        hour = self._clock_hour(now)
        qday = self._daily_values(q_template)
        if hour is None or qday is None:
            return None
        fday = self._daily_values(flow_template)
        if fday is None:
            fday = qday / (_K_COOL * _DT_NOM)

        # Anchor times come from the causal day template and stay fixed for
        # the whole day. Rolling h1..h6 may resize an anchor, never move it.
        qbase = self._smooth_daily(qday)
        legacy = os.getenv("NP_MPC_DAILY_LEGACY", "").strip().lower() in (
            "1", "true", "yes",
        )
        if legacy:
            lo0, lo1, hi0, hi1 = 2, 5, 10, 17
        else:
            lo0, lo1 = self.daily_trough_hours
            hi0, hi1 = self.daily_peak_hours
        base_trough_h = min(range(lo0, lo1 + 1), key=lambda h: float(qbase[h]))
        base_peak_h = max(range(hi0, hi1 + 1), key=lambda h: float(qbase[h]))

        # Replace only hours known by the live direct forecast. No future
        # measured Q enters this template.
        for i, q in enumerate(qs[: self.H]):
            h = (hour + i) % 24
            if np.isfinite(q) and q > 0:
                qday[h] = float(q)
            if flow_window and i < len(flow_window):
                try:
                    fl = float(flow_window[i])
                except (TypeError, ValueError):
                    fl = float("nan")
                if np.isfinite(fl) and fl > 0:
                    fday[h] = fl

        qsmooth = self._smooth_daily(qday)
        fsmooth = self._smooth_daily(fday)
        day = self._clock_day(now)
        if day != self._daily_day:
            self._daily_day = day
            self._daily_peak_h = base_peak_h
            self._daily_trough_h = base_trough_h
            self._daily_leg = ""
            self._daily_scheduled_n_state = None
        peak_h = int(self._daily_peak_h if self._daily_peak_h is not None else base_peak_h)
        trough_h = int(
            self._daily_trough_h if self._daily_trough_h is not None else base_trough_h
        )
        # Before an anchor is reached, direct h1..h6 may move it later.
        # Never move it behind the current hour: that would create a second
        # daily reversal after the controller has started the other leg.
        peak_new = max(range(hi0, hi1 + 1), key=lambda h: float(qsmooth[h]))
        if (
            hour <= peak_h
            and peak_new > peak_h
            and float(qsmooth[peak_new]) > float(qsmooth[peak_h]) * 1.01
        ):
            peak_h = peak_new
            self._daily_peak_h = peak_h
        trough_new = min(range(lo0, lo1 + 1), key=lambda h: float(qsmooth[h]))
        if (
            hour <= trough_h
            and trough_new > trough_h
            and float(qsmooth[trough_new]) < float(qsmooth[trough_h]) * 0.99
        ):
            trough_h = trough_new
            self._daily_trough_h = trough_h
        peak_q = float(qsmooth[peak_h]) * (1.0 + max(0.0, self.margin))
        peak_f = float(fsmooth[peak_h]) * (1.0 + max(0.0, self.margin))
        trough_q = float(qsmooth[trough_h])
        trough_f = float(fsmooth[trough_h])
        peak_j = self._anchor_index(peak_q, peak_f)
        trough_j = self._anchor_index(trough_q, trough_f)
        if peak_j is None or trough_j is None:
            return None

        n_lo, n_hi = len(self.sets[trough_j]), len(self.sets[peak_j])
        legacy = os.getenv("NP_MPC_DAILY_LEGACY", "").strip().lower() in (
            "1", "true", "yes",
        )
        if legacy and trough_h <= hour < peak_h:
            phase, kind = "legacy_climb", "peak"
            steps = peak_h - hour
            span = max(1, peak_h - trough_h)
            progress = (hour - trough_h) / span
        elif legacy:
            phase, kind = "legacy_drop", "trough"
            steps = (trough_h - hour) % 24
            span = max(1, (trough_h + 24) - peak_h)
            progress = ((hour - peak_h) % 24) / span
        elif 6 <= hour < peak_h:
            phase, kind = "climb", "peak"
            steps = peak_h - hour
            span = max(1, peak_h - 6)
            progress = (hour - 6) / span
        elif hour >= peak_h:
            # Production: the peak hour itself is already the drop.
            phase, kind = "drop", "trough"
            steps = (trough_h - hour) % 24
            span = max(1, (trough_h + 24) - peak_h)
            progress = ((hour - peak_h) % 24) / span
        else:
            phase, kind = "valley", "trough"
            steps, progress = 0, 1.0
        steps = max(0, int(steps))
        if kind == "peak":
            scheduled_n = int(round(n_lo + progress * (n_hi - n_lo)))
            anchor_q, anchor_f = peak_q, peak_f
        else:
            scheduled_n = int(round(n_hi - progress * (n_hi - n_lo)))
            anchor_q, anchor_f = trough_q, trough_f
        scheduled_n = max(min(n_lo, n_hi), min(max(n_lo, n_hi), scheduled_n))
        if kind != self._daily_leg:
            self._daily_leg = kind
            self._daily_scheduled_n_state = len(self.prev) if self.prev else scheduled_n
        if self._daily_scheduled_n_state is not None:
            if kind == "peak":
                scheduled_n = max(int(self._daily_scheduled_n_state), scheduled_n)
            else:
                scheduled_n = min(int(self._daily_scheduled_n_state), scheduled_n)
        self._daily_scheduled_n_state = scheduled_n
        return {
            "hour": hour,
            "kind": kind,
            "steps": steps,
            "scheduled_n": scheduled_n,
            "peak_h": peak_h,
            "trough_h": trough_h,
            "peak_q": peak_q,
            "trough_q": trough_q,
            "anchor_q": anchor_q,
            "anchor_flow": anchor_f,
            "phase": phase,
            "peak_n": n_hi,
            "trough_n": n_lo,
        }

    def _dest_slot(self, qs) -> tuple[int, str]:
        """Peak on a climb, trough on a night drop, else this hour."""
        if self._daily_ctx:
            return min(int(self._daily_ctx["steps"]), max(0, len(qs) - 1)), \
                str(self._daily_ctx["kind"])
        i_peak = int(max(range(len(qs)), key=lambda k: float(qs[k])))
        i_trough = int(min(range(len(qs)), key=lambda k: float(qs[k])))
        q0 = float(qs[0])
        if q0 <= 0:
            return 0, "now"
        amp_up = float(qs[i_peak]) / q0 - 1.0 if i_peak > 0 else 0.0
        amp_dn = 1.0 - float(qs[i_trough]) / q0 if i_trough > 0 else 0.0
        if amp_dn >= amp_up and amp_dn >= 0.02:
            return i_trough, "trough"
        if amp_up >= 0.02:
            return i_peak, "peak"
        return 0, "now"

    def _resolve_target(self, valid, cost, prev_set, info, qs=None, flows=None) -> int:
        """Destination-slot energy winner. Near-ties prefer fewer machines."""
        banned = self._banned()
        pool = [int(j) for j in valid if self.sets[int(j)].isdisjoint(banned)]
        dest_kind = "now"
        dest_kw = None
        if qs and flows:
            self._last_q0 = float(qs[0])
            self._last_flow0 = float(flows[0])
            self._hour0_kw = self._dest_energy(float(qs[0]))
            i_dest, dest_kind = self._dest_slot(qs)
            dest_q = (
                float(self._daily_ctx["anchor_q"])
                if self._daily_ctx else float(qs[i_dest])
            )
            dest_flow = (
                float(self._daily_ctx["anchor_flow"])
                if self._daily_ctx else float(flows[i_dest])
            )
            info["dest_q"] = round(dest_q / 1000.0, 2)
            info["dest_h"] = int(i_dest)
            info["dest_kind"] = dest_kind
            dest_kw = self._dest_energy(dest_q)
            cover = [
                j for j in range(len(self.combos))
                if self.sets[j].isdisjoint(banned)
                and self._covers_need(j, dest_q, dest_flow)
                and np.isfinite(dest_kw[j])
            ]
            if cover:
                pool = cover
        else:
            self._last_q0 = None
            self._last_flow0 = None
            self._hour0_kw = None
        if not pool:
            pool = [int(j) for j in valid]
        def _finite_dk(j: int) -> float:
            if dest_kw is None:
                return float("inf")
            dk = float(dest_kw[j])
            return dk if np.isfinite(dk) else float("inf")

        best_dk = min((_finite_dk(j) for j in pool), default=float("inf"))
        # A small machine (1-1..1-4) only enters the target when it beats the
        # cheapest all-large combo by more than hysteresis. Marginal COP
        # gaps were turning into hourly add/drop.
        large_best = min(
            (
                float(cost[j])
                for j in pool
                if j < len(cost)
                and np.isfinite(cost[j])
                and all(self.annex.get(u, 0.0) >= 7000.0 for u in self.sets[j])
            ),
            default=float("inf"),
        )
        hyst_tol = 1.0 + max(self.hyst, 0.02)

        def rank_key(j: int):
            dk = _finite_dk(j)
            wc = float(cost[j]) if j < len(cost) and np.isfinite(cost[j]) else float("inf")
            has_small = any(self.annex.get(u, 0.0) < 7000.0 for u in self.sets[j])
            # Compare on the 6h window cost, not the single destination hour.
            # A small machine that is only cheaper at the peak hour does not
            # get switched on for that hour and off again.
            small_not_worth = has_small and (
                not np.isfinite(large_best) or wc > large_best / hyst_tol
            )
            near_hyst = np.isfinite(dk) and np.isfinite(best_dk) and dk <= best_dk * hyst_tol
            no_swap = bool(prev_set) and (self.sets[j] <= prev_set or self.sets[j] >= prev_set)
            near_best = np.isfinite(dk) and np.isfinite(best_dk) and dk <= best_dk * 1.02
            tier = 3
            if not small_not_worth and near_hyst and no_swap:
                tier = 0
            elif not small_not_worth and near_best:
                tier = 1
            elif np.isfinite(dk) and not small_not_worth:
                tier = 2
            return (
                tier,
                len(self.sets[j]) if tier <= 1 else 0,
                len(self.sets[j] ^ prev_set) if prev_set else 0,
                dk if np.isfinite(dk) else wc,
                wc,
                float(self.caps[j]),
                int(j),
            )

        tj = min(pool, key=rank_key)
        fresh = self.combos[tj]
        info["fresh_target"] = "+".join(fresh)
        cj = self.idx_of.get(self.committed) if self.committed else None
        pool_set = {int(j) for j in pool}
        still_ok = cj is not None and cj in pool_set
        if self.target_confirm <= 1 or not self.committed:
            return self._adopt_target(fresh, "fresh", info)
        if not still_ok:
            return self._adopt_target(fresh, "fallback", info)
        if (
            dest_kind == "trough"
            and qs is not None
            and len(qs) >= 2
            and float(qs[0]) > 0
            and (1.0 - float(qs[1]) / float(qs[0])) >= abs(self.demand_jump) - 0.02
        ):
            return self._adopt_target(fresh, "fresh", info)
        if (
            dest_kind == "trough"
            and prev_set
            and qs is not None
        ):
            dest_q = (
                float(self._daily_ctx["anchor_q"])
                if self._daily_ctx else float(qs[i_dest])
            )
            pj = self.idx_of.get(self.prev)
            if pj is not None and float(self.mns[pj]) > dest_q + 1e-6:
                return self._adopt_target(fresh, "fresh", info)
        if fresh == self.committed:
            self._target_challenger = ()
            self._target_challenger_n = 0
            info["target_keep"] = "same"
            return int(cj)
        if fresh == self._target_challenger:
            self._target_challenger_n += 1
        else:
            self._target_challenger = fresh
            self._target_challenger_n = 1
        if self._target_challenger_n >= self.target_confirm:
            return self._adopt_target(fresh, "confirm", info)
        info["target_keep"] = "hold"
        return int(cj)

    def _step_ok_hour0(self, j: int | None, valid_set: set[int]) -> bool:
        if j is None:
            return False
        if not self.sets[int(j)].isdisjoint(self._banned()):
            return False
        if int(j) in valid_set:
            return True
        if self._last_q0 is not None and self._last_flow0 is not None:
            hkw = getattr(self, "_hour0_kw", None)
            ok_kw = hkw is not None and np.isfinite(hkw[int(j)])
            return ok_kw and self._covers_need(int(j), self._last_q0, self._last_flow0)
        return False

    def _step_score(self, j: int, cost) -> float:
        c = float(cost[int(j)]) if int(j) < len(cost) else float("inf")
        if np.isfinite(c):
            return c
        hkw = getattr(self, "_hour0_kw", None)
        if hkw is not None and np.isfinite(hkw[int(j)]):
            return float(hkw[int(j)])
        return float(self.caps[int(j)])

    def _path_step(self, prev_set, target_set, valid, cost):
        """One hour toward TARGET. Hold if adding a large unit fails hour-0."""
        valid_set = {int(j) for j in valid}
        to_add = target_set - prev_set
        to_drop = prev_set - target_set
        blocked = self._fresh_units()
        rest = self._resting_units()
        if not to_add and not to_drop:
            j = self._j_of(prev_set)
            return (int(j), "hold", 0) if j is not None else None

        shrinking_count = len(target_set) < len(prev_set)
        if shrinking_count and to_drop:
            drop_js = []
            for u in to_drop:
                if u in blocked:
                    continue
                j = self._j_of(prev_set - {u})
                if self._step_ok_hour0(j, valid_set):
                    drop_js.append((
                        self._step_score(int(j), cost),
                        float(self.mns[int(j)]),
                        int(j),
                    ))
            if drop_js:
                return min(drop_js)[-1], "shrink", 1

        if to_add and to_drop:
            swap_js = []
            for u in to_drop:
                if u in blocked:
                    continue
                for v in to_add:
                    if v in rest:
                        continue
                    j = self._j_of((prev_set - {u}) | {v})
                    if self._step_ok_hour0(j, valid_set):
                        swap_js.append((
                            -float(self.annex[v]),
                            self._step_score(int(j), cost),
                            int(j),
                        ))
            if swap_js:
                return min(swap_js)[-1], "swap", 1

        add_js = []
        if to_add and len(prev_set) < MAX_COMBO_SIZE:
            elig = [
                u for u in to_add
                if u not in rest
                and not any(
                    x.split("-")[0] == u.split("-")[0]
                    and _tonnage_tier(x, self.annex)
                    == _tonnage_tier(u, self.annex)
                    for x in to_drop
                )
            ]
            max_tier = max((float(self.annex[u]) for u in elig), default=0.0)
            for u in elig:
                j = self._j_of(prev_set | {u})
                if j is not None and j in valid_set:
                    add_js.append((
                        -float(self.annex[u]),
                        self._step_score(int(j), cost),
                        int(j),
                    ))
            pj = self._j_of(prev_set)
            hold_ok = self._step_ok_hour0(pj, valid_set)
            if add_js:
                best_tier = -float(min(add_js)[0])
                if hold_ok and best_tier + 1e-6 < max_tier:
                    return int(pj), "hold", 0
                return min(add_js)[-1], "grow", 1
            if hold_ok:
                return int(pj), "hold", 0

        drop_js = []
        for u in to_drop:
            if u in blocked:
                continue
            j = self._j_of(prev_set - {u})
            if self._step_ok_hour0(j, valid_set):
                drop_js.append((
                    self._step_score(int(j), cost),
                    float(self.mns[int(j)]),
                    int(j),
                ))
        if drop_js:
            return min(drop_js)[-1], "shrink", 1
        if to_drop and to_add:
            tj = self._j_of(target_set)
            if (
                self._step_ok_hour0(tj, valid_set)
                and not (to_drop & blocked)
                and not (to_add & rest)
            ):
                return int(tj), "jump", len(target_set.symmetric_difference(prev_set))
        return None

    def _steps_to_dest(self, qs: list[float]) -> int:
        if not qs:
            return 0
        if self._daily_ctx:
            return int(self._daily_ctx["steps"])
        return int(self._dest_slot(qs)[0])

    def _path_need(self, prev_set, target_set, qs: list[float]) -> int:
        kind = self._dest_slot(qs)[1] if qs else "now"
        if kind == "trough":
            return len(prev_set - target_set)
        return len(target_set - prev_set)

    def _path_can_reach(self, prev_set, target_set, qs: list[float]) -> bool:
        """True if one machine per hour until dest lands on TARGET."""
        return self._path_need(prev_set, target_set, qs) <= self._steps_to_dest(qs)

    def _catchup_n(self, prev_set, target_set, qs: list[float]) -> int:
        """How many machines this spike hour must move to still arrive."""
        need = self._path_need(prev_set, target_set, qs)
        steps = self._steps_to_dest(qs)
        if steps <= 1:
            return need
        return max(1, need - (steps - 1))

    def _path_add_n(self, prev_set, target_set, n: int, legal, cost):
        """Add n target machines, or hold if the current plant already covers hour-0."""
        legal_set = {int(j) for j in legal}
        pj = self._j_of(prev_set)
        if self._step_ok_hour0(pj, legal_set):
            return int(pj), "hold", 0
        rest = self._resting_units()
        to_add = (target_set - prev_set) - rest
        if not to_add or n <= 0:
            return None
        n = min(int(n), len(to_add))
        if n >= len(to_add):
            j = self._j_of(prev_set | to_add)
            if j is not None and j in legal_set:
                return int(j), "target", len(to_add)
            return None
        best = None
        for subset in itertools.combinations(sorted(to_add), n):
            j = self._j_of(prev_set | set(subset))
            if j is None or j not in legal_set:
                continue
            c = float(cost[j]) if np.isfinite(cost[j]) else float(self.caps[j])
            rec = (c, int(j))
            if best is None or rec < best:
                best = rec
        if best is None:
            return None
        return best[1], "grow", n

    def _path_drop_n(self, prev_set, target_set, n: int, legal, cost):
        """Drop n extra machines toward the trough target."""
        legal_set = {int(j) for j in legal}
        to_drop = [u for u in sorted(prev_set - target_set)
                   if u not in self._fresh_units()]
        if not to_drop or n <= 0:
            return None
        n = min(int(n), len(to_drop))
        best = None
        for subset in itertools.combinations(to_drop, n):
            # A trough move is a pure drop. Landing on target_set used to
            # smuggle replacement units in and could also remove a fresh unit
            # that min_run had excluded from to_drop.
            j = self._j_of(prev_set - set(subset))
            if j is None or j not in legal_set:
                continue
            c = float(cost[j]) if np.isfinite(cost[j]) else float(self.caps[j])
            rec = (c, int(j))
            if best is None or rec < best:
                best = rec
        if best is None:
            return None
        return best[1], "shrink", n

    def _force_drop_mincap(self, prev_set, target_set, legal, cost, qs, dest_h):
        """Current plant and every -1 neighbor fail dest mincap. Drop 2+.

        This hour's cap/flow still have to pass: ``legal`` is the window
        set, so a drop that overloads hour-0 never appears here.
        """
        pj = self.idx_of.get(self.prev)
        if pj is None or not qs or not prev_set or prev_set == target_set:
            return None
        dest_q = (
            float(self._daily_ctx["anchor_q"])
            if self._daily_ctx
            else float(qs[min(int(dest_h), len(qs) - 1)])
        )
        if float(self.mns[pj]) <= dest_q + 1e-6:
            return None
        need = len(prev_set - target_set)
        if need <= 0:
            return None
        for n in range(max(int(need), 2), 1, -1):
            hit = self._path_drop_n(prev_set, target_set, n, legal, cost)
            if hit is not None:
                return hit
        return self._path_drop_n(prev_set, target_set, 1, legal, cost)

    def _forecast_rise(self, qs: list[float]) -> float:
        """Fractional rise from this hour to the next hour, not the window peak."""
        if len(qs) < 2 or float(qs[0]) <= 0:
            return 0.0
        return (float(qs[1]) - float(qs[0])) / float(qs[0])

    def _slot_flow(self, flow_window, i: int, q: float) -> float:
        if flow_window and i < len(flow_window):
            try:
                fv = float(flow_window[i])
            except (TypeError, ValueError):
                fv = float("nan")
            if np.isfinite(fv) and fv > 0:
                return fv
        return float(q) / (_K_COOL * _DT_NOM)

    def _covers_need(self, j: int, q: float, flow: float) -> bool:
        """This hour fits the combo: not above nameplate, not below minimum load."""
        if float(self.mns[j]) - 1e-6 > float(q):
            return False
        if float(self.caps[j]) + 1e-6 < float(q):
            return False
        if self.use_flow_filter and float(self.flow_caps[j]) + 1e-6 < float(flow):
            return False
        return True

    def _hour0_gates(self, qs, flows, capacity_q0, capacity_flow0):
        """This-hour Q/flow the committed plant must cover. Dest is irrelevant.

        Point forecast only. The old q+p99 pad is ignored so a second gate
        cannot slap a 1-x patch onto a plant that already covers h1.
        """
        del capacity_q0, capacity_flow0
        q0 = float(qs[0]) if qs else 0.0
        f0 = float(flows[0]) if flows else 0.0
        return q0, f0

    def _jump_cover_hour0(self, prev_set, q: float, flow: float, valid, cost):
        """Cover hour-0 by a pure drop first, then dest/energy, not smallest nameplate."""
        rest = self._resting_units()
        blocked = self._fresh_units()
        banned = self._banned()
        target_set = frozenset(self.committed) if self.committed else frozenset()
        valid_set = {int(j) for j in (valid if valid is not None else ())}
        hkw = self._dest_energy(float(q))

        def rank(j, allow_rest):
            s = self.sets[int(j)]
            if not s.isdisjoint(banned):
                return None
            if not self._covers_need(int(j), q, flow):
                return None
            dropped = prev_set - s
            if dropped & blocked:
                return None
            added = s - prev_set
            if not allow_rest and (added & rest):
                return None
            dk = float(hkw[j]) if np.isfinite(hkw[j]) else float("inf")
            wc = float(cost[j]) if j < len(cost) and np.isfinite(cost[j]) else dk
            return (
                len(added),
                len(s),
                0 if s <= (prev_set | target_set) else 1,
                0 if int(j) in valid_set else 1,
                len(dropped),
                0 if np.isfinite(dk) else 1,
                dk,
                wc,
                float(self.caps[j]),
                int(j),
            )

        for allow_rest in (False, True):
            best = None
            for j in range(len(self.combos)):
                rec = rank(int(j), allow_rest)
                if rec is not None and (best is None or rec < best):
                    best = rec
            if best is not None:
                j = best[-1]
                return int(j), len(self.sets[j].symmetric_difference(prev_set))
        return None

    def _one_add_covers(self, prev_set, q: float, flow: float) -> bool:
        """True if some single added machine lets prev carry q and flow."""
        if len(prev_set) + 1 > MAX_COMBO_SIZE:
            return False
        for u in self.have:
            if u in prev_set:
                continue
            j = self._j_of(prev_set | {u})
            if j is not None and self._covers_need(j, q, flow):
                return True
        return False

    def _best_cover(self, q: float, flow: float, cost) -> int | None:
        best = None
        best_key = None
        for j in range(len(self.combos)):
            if not self._covers_need(j, q, flow):
                continue
            c = float(cost[j]) if np.isfinite(cost[j]) else float(self.caps[j])
            key = (0 if np.isfinite(cost[j]) else 1, c, float(self.caps[j]))
            if best_key is None or key < best_key:
                best = j
                best_key = key
        return best

    def _overload_hours(self, j: int, qs, flows) -> int:
        n = 0
        for i, q in enumerate(qs):
            if not self._covers_need(j, float(q), float(flows[i])):
                n += 1
        return n

    def _stable_hours(self, j: int, qs, flows) -> int:
        n = 0
        for i, q in enumerate(qs):
            qf = float(q)
            if self._covers_need(j, qf, float(flows[i])) and float(self.mns[j]) <= qf + 1e-6:
                n += 1
        return n

    def _jump_choice(self, qs, flows, cost, info):
        """Cover the next hour, or the remaining peak if that is better.

        Better means strictly less overload, strictly more hours that stay
        inside min/max/flow, or a lower finite window cost.
        """
        q_next = float(qs[1])
        f_next = float(flows[1])
        i_peak = max(range(len(qs)), key=lambda i: float(qs[i]))
        q_peak = float(qs[i_peak])
        f_peak = float(flows[i_peak])
        meet = self._best_cover(q_next, f_next, cost)
        peak = self._best_cover(q_peak, f_peak, cost)
        info["jump_next"] = "" if meet is None else "+".join(self.combos[meet])
        info["jump_peak"] = "" if peak is None else "+".join(self.combos[peak])
        if meet is None:
            return peak, "demand_jump_peak"
        if peak is None or peak == meet:
            return meet, "demand_jump_next"
        over_m = self._overload_hours(meet, qs, flows)
        over_p = self._overload_hours(peak, qs, flows)
        stab_m = self._stable_hours(meet, qs, flows)
        stab_p = self._stable_hours(peak, qs, flows)
        cost_m = float(cost[meet]) if np.isfinite(cost[meet]) else float("inf")
        cost_p = float(cost[peak]) if np.isfinite(cost[peak]) else float("inf")
        info["jump_overload"] = (over_m, over_p)
        better = (
            over_p < over_m
            or stab_p > stab_m
            or (np.isfinite(cost_p) and cost_p < cost_m)
        )
        if better:
            return peak, "demand_jump_peak"
        return meet, "demand_jump_next"

    def _load_trend(self, qs: list[float]) -> float:
        """Signed kWr/h trend over the forecast head (mean of the next slots)."""
        if len(qs) < 2:
            return 0.0
        look = qs[1:max(2, min(len(qs), 1 + self.trend_h))]
        if not look:
            return 0.0
        return (float(np.mean(look)) - float(qs[0])) / max(1, len(look))

    def _soft_hold_ok(self, pj, prev_set, qs, flow0) -> bool:
        """May we keep prev even though it fails the strict min-load test?

        Running one machine-hour slightly under its minimum loading beats
        cycling a chiller, so prev is held while its min load stays within
        (1 + min_slack) of the required load. Capacity and flow stay hard.
        """
        if pj is None or not qs:
            return False
        q0 = float(qs[0])
        if not (q0 <= self.caps[pj] + 1e-6):
            return False
        # The flow gate is HARD. It used to be checked only on the
        # over-provisioned branch below, so a held combo could carry more
        # flow than its chillers can pass (2 hours in the 2026-08 week:
        # holding 2-5 alone against 761 L/s while its nameplate is 681).
        if self.use_flow_filter and flow0 is not None:
            if self.flow_caps[pj] < float(flow0):
                return False
        if self.mns[pj] <= q0 + 1e-6:
            return True                              # min-load side is fine
        # over-provisioned: hold only inside the slack band
        if self.min_slack <= 0:
            return False
        if self.mns[pj] > q0 * (1.0 + self.min_slack):
            return False
        return True

    def _survives(self, j: int, qs: list[float]) -> bool:
        """Would combo j stay justified for the next ``min_run`` slots?

        This is the path-planning test: refuse to start a machine that the
        forecast turns redundant within its minimum run, and refuse to stop
        one the forecast will need back inside the minimum off time.
        """
        if self.min_run <= 0 or len(qs) < 2:
            return True
        look = qs[:max(1, min(len(qs), self.min_run))]
        slack = max(0.0, self.min_slack)
        for q in look:
            qf = float(q) * (1.0 + self.margin)
            if not (qf < self.caps[j]):
                return False
            if self.mns[j] >= qf * (1.0 + slack):
                return False
        return True

    def _path_primary(self, valid, cost, feas, prev_set, qs, info, flow0=None):
        """Next combo along a monotone add/drop path.

          * a move is a pure add or a pure drop -- never a swap, so no
            small<->medium<->large tier exchange can happen in one hour;
          * add only while the forecast load rises, drop only while it falls
            (safety overrides when prev no longer fits);
          * per-unit minimum run: a unit that just started cannot be dropped,
            one that just stopped cannot be re-added;
          * hysteresis: a move must beat holding by more than hyst.
        """
        pj = self.idx_of.get(self.prev) if self.prev else None
        strict_ok = pj is not None and feas[pj] and np.isfinite(cost[pj])
        soft_ok = self._soft_hold_ok(pj, prev_set, qs, flow0)
        hold_ok = strict_ok or soft_ok
        trend = self._load_trend(qs)
        dead = abs(float(qs[0])) * self.flat_band if qs else 0.0
        rising = trend > dead
        falling = trend < -dead
        t = self.hour_t
        run = self.min_run
        hot = {u for u in prev_set
               if run > 0 and t - self.chiller_start.get(u, t) < run}
        cold = {u for u, ts in self.chiller_stop.items()
                if u not in prev_set and run > 0 and t - ts < run}

        # starting from nothing: no direction rule to honour
        free_start = not prev_set
        moves: list[tuple[int, float]] = []
        lasting: list[tuple[int, float]] = []
        locked: list[tuple[int, float]] = []
        for j in valid:
            s = self.sets[j]
            if s == prev_set:
                continue
            added = s - prev_set
            dropped = prev_set - s
            if added and dropped:
                continue                       # swap -> tier jump, forbidden
            if (added & cold) or (dropped & hot):
                continue                       # minimum run/off time
            p = float(cost[j])
            if not np.isfinite(p):
                continue
            locked.append((int(j), p))
            if self._survives(j, qs):
                lasting.append((int(j), p))
            if free_start:
                moves.append((int(j), p))
            elif added:
                if rising or not hold_ok:
                    moves.append((int(j), p))
            else:
                if falling or not hold_ok:
                    moves.append((int(j), p))

        forced = None
        if moves:
            # prefer a move the forecast will not have to undo
            pool = [m for m in moves if m in lasting] or moves
            bj, bp = min(pool, key=lambda x: x[1])
        elif hold_ok:
            info["reason"] = "hold_no_move" if strict_ok else "hold_under_min"
            return pj
        elif locked:
            bj, _ = min(locked, key=lambda x: x[1])
            forced = "override_locked"
        else:
            relax = [(int(j), float(cost[j])) for j in valid
                     if not ((self.sets[j] - prev_set) and (prev_set - self.sets[j]))]
            if relax:
                bj, _ = min(relax, key=lambda x: x[1])
                forced = "override_relax"
            else:
                bj = int(min(valid, key=lambda j: float(cost[j])))
                forced = "override"
        if forced is not None:
            info["reason"] = forced
            if os.getenv("NP_MPC_DEBUG", "").strip().lower() not in ("", "0", "false", "no", "off"):
                n_sup = sum(1 for j in valid if self.sets[j] >= prev_set)
                n_sub = sum(1 for j in valid if self.sets[j] <= prev_set)
                print(f"[PATH] t={self.hour_t} {forced} prev={sorted(prev_set)} "
                      f"q0={qs[0] if qs else None:.0f} n_valid={len(valid)} "
                      f"sup={n_sup} sub={n_sub} hot={sorted(hot)} cold={sorted(cold)} "
                      f"hold_ok={hold_ok} strict={strict_ok} soft={soft_ok}")
            return bj

        if hold_ok:
            if not strict_ok:
                info["reason"] = "hold_under_min"
                return pj
            sp = float(cost[pj])
            if sp <= bp * (1.0 + self.hyst):
                info["reason"] = "hold_hyst"
                return pj
        info["reason"] = "add" if self.sets[bj] - prev_set else "drop"
        info["trend_kwr_h"] = round(trend, 1)
        info["window_cost_kw"] = round(bp, 1)
        return bj

    def candidates(
        self,
        q_window: list[float],
        top_n: int = 8,
        flow_window: list[float] | None = None,
        tci_window: list[float] | None = None,
        wb_window: list[float] | None = None,
        sea_window: list[float] | None = None,
        capacity_q0: float | None = None,
        capacity_flow0: float | None = None,
        now=None,
        daily_q_template=None,
        daily_flow_template=None,
    ) -> list[tuple[list[str], dict]]:
        self._cur_tci = next(
            (float(t) for t in (tci_window or ()) if t is not None and np.isfinite(t)),
            None,
        )
        self._cur_sea = next(
            (float(t) for t in (sea_window or ()) if t is not None and np.isfinite(t)),
            self._cur_tci,
        )
        if self.persist_h0 and q_window:
            q0 = next((float(q) for q in q_window if q is not None and np.isfinite(q) and float(q) > 0), None)
            if q0 is not None:
                q_window = [q0] * self.H
                if flow_window:
                    flow_window = [flow_window[0]] * self.H
                if tci_window:
                    tci_window = [tci_window[0]] * self.H
                if wb_window:
                    wb_window = [wb_window[0]] * self.H
                if sea_window:
                    sea_window = [sea_window[0]] * self.H
        feas, cost = self._window_cost_feas(q_window, flow_window, tci_window,
                                            wb_window, sea_window, capacity_q0,
                                            capacity_flow0)
        window_used = min(self.H, len([
            q for q in q_window
            if q is not None and np.isfinite(q) and q > 0
        ]))
        if not feas.any() and window_used > 1:
            fw0 = None if not flow_window else list(flow_window)[:1]
            tw0 = None if not tci_window else list(tci_window)[:1]
            wb0 = None if not wb_window else list(wb_window)[:1]
            sw0 = None if not sea_window else list(sea_window)[:1]
            feas, cost = self._window_cost_feas(q_window[:1], fw0, tw0,
                                                wb0, sw0, capacity_q0,
                                                capacity_flow0)
            window_used = 1

        info = {
            "window_h": window_used,
            "margin": self.margin, "hyst": self.hyst,
            "inertia": self.inertia, "dwell": self.dwell,
            "grow_slack": self.grow_slack,
            "n_feasible": int(feas.sum()),
        }
        valid = np.where(feas & np.isfinite(cost))[0]
        feedback_guard = False
        prev_idx = self.idx_of.get(self.prev)
        if (
            self.prev
            and prev_idx is not None
            and self.last_measured_q_kwr is not None
            and self.last_measured_q_kwr
            >= self.feedback_hold_ratio * float(self.caps[prev_idx])
        ):
            keep = np.array(
                [j for j in valid if frozenset(self.prev) <= self.sets[int(j)]],
                dtype=int,
            )
            if keep.size:
                valid = keep
                feedback_guard = True
        info["feedback_hold_or_grow"] = feedback_guard
        if capacity_q0 is not None:
            info["capacity_q0"] = round(float(capacity_q0), 1)
        if capacity_flow0 is not None:
            info["capacity_flow0"] = round(float(capacity_flow0), 1)
        if valid.size == 0:
            info["reason"] = "no_feasible_combo"
            return []

        prev_set = frozenset(self.prev)
        qs = [float(q) for q in q_window
              if q is not None and np.isfinite(q) and q > 0][: self.H]
        primary = None
        if self.rules == "path":
            flows = [
                self._slot_flow(flow_window, i, q) for i, q in enumerate(qs)
            ]
            self._daily_ctx = self._prepare_daily_context(
                now, daily_q_template, daily_flow_template, qs, flow_window,
            )
            if self._daily_ctx:
                info.update({
                    "daily_kind": self._daily_ctx["kind"],
                    "daily_phase": self._daily_ctx.get("phase"),
                    "daily_peak_h": self._daily_ctx["peak_h"],
                    "daily_trough_h": self._daily_ctx["trough_h"],
                    "daily_peak_q_mw": round(self._daily_ctx["peak_q"] / 1000.0, 2),
                    "daily_trough_q_mw": round(self._daily_ctx["trough_q"] / 1000.0, 2),
                    "daily_scheduled_n": self._daily_ctx["scheduled_n"],
                    "daily_peak_n": self._daily_ctx["peak_n"],
                    "daily_trough_n": self._daily_ctx["trough_n"],
                })
            tj = self._resolve_target(valid, cost, prev_set, info, qs, flows)
            target_set = self.sets[tj]
            info["target"] = "+".join(self.combos[tj])
            pj = self.idx_of.get(self.prev)
            stay = False
            held_h = self._held_hours(now)
            in_dwell = self.dwell > 0 and held_h < float(self.dwell)
            info["held_h"] = round(held_h, 2)
            if pj is not None and feas[pj] and np.isfinite(cost[pj]):
                close = float(cost[pj]) <= float(cost[tj]) * (1.0 + max(self.hyst, 0.0))
                if prev_set == target_set:
                    stay, info["reason"] = True, "pick"
                elif close and in_dwell:
                    stay, info["reason"] = True, "dwell_hold"
                elif close and self.hyst > 0:
                    stay, info["reason"] = True, "pick"
            daily_hold = False
            if self._daily_ctx and pj is not None and prev_set and qs:
                scheduled_n = int(self._daily_ctx["scheduled_n"])
                direction_done = (
                    len(prev_set) >= scheduled_n
                    if self._daily_ctx["kind"] == "peak"
                    else len(prev_set) <= scheduled_n
                )
                q_gate, f_gate = self._hour0_gates(
                    qs, flows, capacity_q0, capacity_flow0,
                )
                if direction_done and self._covers_need(pj, q_gate, f_gate):
                    stay = True
                    daily_hold = True
                    info["reason"] = "daily_schedule_hold"
            rise = self._forecast_rise(qs)
            info["demand_rise"] = round(rise, 3)
            dest_h, dest_kind = self._dest_slot(qs) if qs else (0, "now")
            info["dest_kind"] = dest_kind
            # When pj is already feasible for the full 6h window (feas[pj]=True)
            # and within hysteresis (stay=True), do NOT override stay=False just
            # because dest_kind is peak/trough; only break stay if hyst==0.
            if stay and prev_set != target_set and not daily_hold and not in_dwell and self.hyst <= 0:
                if dest_kind == "peak":
                    stay = False
                elif dest_kind == "trough" and len(prev_set) > len(target_set):
                    stay = False
            step_legal = {int(j) for j in valid}
            step_hit = (
                self._path_step(prev_set, target_set, step_legal, cost)
                if prev_set else None
            )
            # Hours-left vs machines-needed is not reach if the next ±1
            # is illegal. Night: every -1 plant still fails trough min-load.
            can_reach = (
                not prev_set
                or not qs
                or prev_set == target_set
                or (
                    self._path_can_reach(prev_set, target_set, qs)
                    and step_hit is not None
                )
            )
            info["path_reach"] = bool(can_reach)
            info["path_need"] = (
                0 if not prev_set or not qs
                else self._path_need(prev_set, target_set, qs)
            )
            spike = (not self._daily_ctx) and (
                dest_kind == "peak" and rise > self.demand_jump
            ) or (
                (not self._daily_ctx)
                and dest_kind == "trough"
                and rise < -(self.demand_jump - 0.02)
            )
            if stay and dest_kind == "trough" and pj is not None and qs:
                dest_q = (
                    float(self._daily_ctx["anchor_q"])
                    if self._daily_ctx
                    else float(qs[min(int(dest_h), len(qs) - 1)])
                )
                if float(self.mns[pj]) > dest_q + 1e-6:
                    stay = False
            if stay and spike and prev_set != target_set:
                stay = False
            if stay:
                primary = pj
                info["step"] = "hold"
            elif (
                prev_set
                and len(qs) >= 2
                and self.demand_jump >= 0
                and spike
                and (
                    (
                        dest_kind == "trough"
                        and prev_set != target_set
                    )
                    or (
                        dest_kind != "trough"
                        and not can_reach
                    )
                )
            ):
                n_move = (
                    self._path_need(prev_set, target_set, qs)
                    if dest_kind == "trough"
                    else self._catchup_n(prev_set, target_set, qs)
                )
                hit = None
                for n in range(int(n_move), 0, -1):
                    hit = (
                        self._path_drop_n(
                            prev_set, target_set, n, step_legal, cost,
                        )
                        if dest_kind == "trough" else
                        self._path_add_n(
                            prev_set, target_set, n, step_legal, cost,
                        )
                    )
                    if hit is not None:
                        break
                if hit is None:
                    hit = step_hit
                if hit is not None:
                    primary, kind, step_n = hit
                    info["reason"] = "demand_jump"
                    info["step"] = kind
                    info["step_n"] = int(step_n)
                elif (
                    int(tj) in step_legal
                    and not self._adds_resting(prev_set, target_set)
                ):
                    primary = tj
                    info["reason"] = "demand_jump"
                    info["step"] = "target"
                    info["step_n"] = len(
                        target_set.symmetric_difference(prev_set)
                    )
            if primary is None:
                hit = step_hit
                if (
                    hit is None
                    and dest_kind == "trough"
                    and prev_set
                    and prev_set != target_set
                ):
                    hit = self._force_drop_mincap(
                        prev_set, target_set, step_legal, cost, qs, dest_h,
                    )
                    if hit is not None:
                        primary, kind, step_n = hit
                        info["reason"] = "mincap_dump"
                        info["step"] = kind
                        info["step_n"] = int(step_n)
                if primary is None and hit is None:
                    # No legal one-unit step: hold if the existing plant can
                    # carry the safety gates. Jumping to the full target here
                    # bypassed min-run and created one-hour start/stop pulses.
                    pj = self.idx_of.get(self.prev)
                    q_gate, f_gate = self._hour0_gates(
                        qs, flows, capacity_q0, capacity_flow0,
                    )
                    hold_safe = (
                        pj is not None
                        and self._covers_need(int(pj), q_gate, f_gate)
                    )
                    if hold_safe:
                        primary = int(pj)
                        info["reason"] = "path_hold_no_legal_step"
                        info["step"] = "hold"
                    else:
                        grow_j = self._grow_from_prev(
                            valid, cost, prev_set, feas,
                        )
                        if (
                            grow_j is not None
                            and len(self.sets[grow_j] - prev_set) == 1
                        ):
                            primary = int(grow_j)
                            info["reason"] = "safety_grow"
                            info["step"] = "grow"
                            info["step_n"] = 1
                        elif not self._adds_resting(prev_set, self.sets[int(tj)]):
                            primary = tj
                            info["reason"] = "safety_jump"
                            info["step"] = "target"
                elif primary is None and hit is not None:
                    primary, kind, step_n = hit
                    info["step"] = kind
                    info["step_n"] = int(step_n)
                    info["reason"] = (
                        "grow" if kind == "grow"
                        else "shrink" if kind == "shrink"
                        else "swap" if kind == "swap"
                        else "pick" if kind == "hold"
                        else "jump"
                    )
            if primary is not None:
                info["window_cost_kw"] = round(float(cost[int(primary)]), 1)
            if qs:
                q_gate, f_gate = self._hour0_gates(
                    qs, flows, capacity_q0, capacity_flow0,
                )
                chosen_ok = (
                    primary is not None
                    and self._covers_need(int(primary), q_gate, f_gate)
                )
                if not chosen_ok:
                    hit = self._jump_cover_hour0(
                        prev_set, q_gate, f_gate, valid, cost,
                    )
                    if hit is not None:
                        primary, step_n = hit
                        info["reason"] = "hour0_jump"
                        info["step"] = "jump"
                        info["step_n"] = int(step_n)
                        c0 = float(cost[int(primary)]) if int(primary) < len(cost) else float("nan")
                        if np.isfinite(c0):
                            info["window_cost_kw"] = round(c0, 1)
        elif self.rules == "local":
            if self.prev and self.dwell > 0 and self._held_hours(now) < float(self.dwell):
                pj = self.idx_of.get(self.prev)
                if pj is not None and feas[pj] and np.isfinite(cost[pj]):
                    primary = pj
                    info["reason"] = "dwell_hold"
            if primary is None:
                flow0 = None
                if flow_window:
                    try:
                        fv0 = float(flow_window[0])
                        flow0 = fv0 if np.isfinite(fv0) and fv0 > 0 else None
                    except (TypeError, ValueError):
                        flow0 = None
                primary = self._path_primary(
                    valid, cost, feas, prev_set, qs, info, flow0=flow0)
        if primary is None:
            best_by_overlap: dict[int, tuple[int, float]] = {}
            for j in valid:
                ov = len(self.sets[j] & prev_set) if prev_set else 0
                p = float(cost[j])
                if ov not in best_by_overlap or p < best_by_overlap[ov][1]:
                    best_by_overlap[ov] = (int(j), p)
            best_j, best_p = min(best_by_overlap.values(), key=lambda x: x[1])
            chosen, bp = best_j, best_p
            if self.inertia > 0 and prev_set:
                for ov in sorted(best_by_overlap, reverse=True):
                    j, p = best_by_overlap[ov]
                    if p <= best_p * (1.0 + self.inertia):
                        chosen, bp = j, p
                        break
            grow_j = self._grow_from_prev(valid, cost, prev_set, feas)
            grew = False
            if grow_j is not None:
                gp = float(cost[grow_j])
                if np.isfinite(gp) and gp <= best_p * (1.0 + self.grow_slack):
                    chosen, bp = grow_j, gp
                    grew = True
                    info["grow_add"] = int(len(self.sets[grow_j]) - len(prev_set))
            if self.hyst > 0 and self.prev:
                pj = self.idx_of.get(self.prev)
                if pj is not None and feas[pj]:
                    sp = float(cost[pj])
                    if np.isfinite(sp) and np.isfinite(bp) and sp <= bp * (1.0 + self.hyst):
                        chosen = pj
                        grew = False
            primary = chosen
            info["reason"] = "grow" if grew else "pick"
            info["window_cost_kw"] = round(float(cost[chosen]), 1)

        ranked = [int(primary)]
        rest = [int(j) for j in valid if int(j) != primary]
        if self.rules == "path" and prev_set:
            # alternatives: legal one-step moves first, then the rest by cost
            def _legal(j: int) -> int:
                s = self.sets[j]
                added, dropped = s - prev_set, prev_set - s
                return 0 if not (added and dropped) else 1
            rest.sort(key=lambda j: (_legal(j), float(cost[j])))
        else:
            rest.sort(key=lambda j: (
                -len(self.sets[j] & prev_set) if prev_set else 0,
                float(cost[j]),
            ))
        ranked.extend(rest[: max(0, top_n - 1)])

        out = []
        for rank, j in enumerate(ranked):
            cinfo = dict(info)
            cinfo["rank"] = rank
            cinfo["combo"] = "+".join(self.combos[j])
            cinfo["reason"] = info["reason"] if rank == 0 else "alt"
            if self.persist_h0:
                cinfo["target"] = cinfo["combo"]
                cinfo["dest_h"] = 0
                cinfo["dest_kind"] = "now"
                cinfo["path"] = [cinfo["combo"]] * self.H
            out.append((list(self.combos[j]), cinfo))
        return out

    def recommend_pumps(self, combo_ids: list[str]) -> dict:
        out = {"swp": [], "chpp": [], "swp_kw": 0.0, "chpp_kw": 0.0}
        j = self.pump_idx_of.get(frozenset(combo_ids))
        if j is None or self.pump_rec[j] is None:
            return out
        chpp_set = self.pump_rec[j]
        out["chpp"] = sorted(chpp_set)
        out["chpp_kw"] = float(self.chpp_kw_arr[j])
        return out

    def recommend_pumps_for_hour(
        self,
        combo_ids: list[str],
        chw_flow_lps: float,
        max_hz: float | None = None,
        load_kwr: float | None = None,
    ) -> dict:
        if self.chpp is not None:
            try:
                out = self._chpp_hour_measured(float(chw_flow_lps))
            except Exception as e:
                print(f"[CHPP] measured dispatch failed ({e}); legacy this hour")
                out = self._chpp_hour_legacy(combo_ids, chw_flow_lps, max_hz)
        else:
            out = self._chpp_hour_legacy(combo_ids, chw_flow_lps, max_hz)
        self._stage_cp_ct(out, combo_ids, load_kwr)
        return out

    def _stage_cp_ct(self, out: dict, combo_ids: list[str],
                     load_kwr: float | None) -> None:
        """Add the CP/CT staging decision to the hourly recommendation.

        CP: operator n = n_tower+1 covering set, walked ±1 per hour
        (jump only if +1 still short). IDs are not pinned.
        CT: cells staged on the cooling load.  Both carry a per-unit
        minimum run so the set does not chatter.  Absent a policy the
        keys stay empty and the caller keeps the parity derivation.
        """
        out.setdefault("cp", [])
        out.setdefault("cp_kw", 0.0)
        out.setdefault("ct", [])
        out.setdefault("ct_kw", 0.0)
        out.setdefault("ct_hz", 0.0)
        if self.cpct is None:
            return
        if load_kwr is None or not np.isfinite(load_kwr):
            print("[CPCT] skip CT staging: no load_kwr")
            return
        n_tower = sum(1 for u in combo_ids if u not in SEA)
        self.cp_t += 1
        self.ct_t += 1
        run = self.cpct.minrun

        def _locks(prev, starts, stops, t):
            on = {u for u in prev if run > 0 and t - starts.get(u, t) < run}
            off = {u for u, ts in stops.items() if u not in prev and run > 0 and t - ts < run}
            return frozenset(on), frozenset(off)

        # ---- CP
        prev_cp = frozenset(self.prev_cp)
        on_l, off_l = _locks(prev_cp, self.cp_start, self.cp_stop, self.cp_t)
        cp_set = self.cpct.cp_for_flow(
            self._tower_flow_lps(combo_ids, float(load_kwr)),
            prev=prev_cp, locked_on=on_l,
            locked_off=off_l,
            n_target=self.cpct.cp_target(n_tower))
        for u in cp_set - prev_cp:
            self.cp_start[u] = self.cp_t
            self.cp_stop.pop(u, None)
        for u in prev_cp - cp_set:
            self.cp_stop[u] = self.cp_t
            self.cp_start.pop(u, None)
        self.prev_cp = sorted(cp_set)
        out["cp"] = sorted(cp_set)
        out["cp_kw"] = self._cp_kw(combo_ids, float(load_kwr))

        # ---- CT
        prev_ct = frozenset(self.prev_ct)
        on_l, off_l = _locks(prev_ct, self.ct_start, self.ct_stop, self.ct_t)
        ct_target = self.cpct.ct_target(float(load_kwr), n_tower)
        ct_set, _ = self.cpct.stage("ct", ct_target, prev_ct, on_l, off_l,
                                    band=self.cpct.ct_band)
        for u in ct_set - prev_ct:
            self.ct_start[u] = self.ct_t
            self.ct_stop.pop(u, None)
        for u in prev_ct - ct_set:
            self.ct_stop[u] = self.ct_t
            self.ct_start.pop(u, None)
        self.prev_ct = sorted(ct_set)
        n_on = len(ct_set)
        out["ct"] = sorted(ct_set)
        out["ct_hz"] = self.cpct.ct_hz_for(n_on, float(load_kwr))
        out["ct_kw"] = self.cpct.ct_kw_at(ct_set, out["ct_hz"])
        out["ct_target"] = int(ct_target)

    def _chpp_hour_measured(self, chw_flow_lps: float) -> dict:
        """Measured-curve dispatch: ±1 per hour toward min-kW, min-run memory."""
        out = {"swp": [], "chpp": [], "swp_kw": 0.0, "chpp_kw": 0.0}
        self.pump_t += 1
        t = self.pump_t
        prev = frozenset(self.prev_chpp)
        run = self.chpp.min_run
        # Missing start time is not "just started". A fresh process seeds
        # last night's written set with an empty pump_start; treating that
        # as t locks every pump ON and we never stage down (chpp_held=40).
        locked_on = {
            u for u in prev
            if run > 0 and u in self.pump_start and t - self.pump_start[u] < run
        }
        locked_off = {u for u, ts in self.pump_stop.items()
                      if u not in prev and run > 0 and t - ts < run}
        rec = self.chpp.dispatch(
            chw_flow_lps, prev=prev,
            locked_on=frozenset(locked_on), locked_off=frozenset(locked_off),
        )
        if rec is None:
            out.update({"chpp": [], "chpp_kw": 0.0, "hz": 0.0, "cap_lps": 0.0})
            self.prev_chpp = []
            self.chpp_held = 0
            return out
        pick = rec["set"]
        for u in pick - prev:
            self.pump_start[u] = t
            self.pump_stop.pop(u, None)
        for u in prev - pick:
            self.pump_stop[u] = t
            self.pump_start.pop(u, None)
        self.chpp_held = self.chpp_held + 1 if pick == prev else 1
        self.prev_chpp = sorted(pick)
        out["chpp"] = sorted(pick)
        out["chpp_kw"] = float(rec["kw"])
        out["hz"] = float(rec["hz"])
        out["cap_lps"] = float(sum(CHPP_MAXFLOW.get(p, 0.0) for p in pick))
        out["min_kw"] = float(self.chpp.min_kw_for_flow(chw_flow_lps))
        return out

    def _chpp_hour_legacy(
        self,
        combo_ids: list[str],
        chw_flow_lps: float,
        max_hz: float | None = None,
    ) -> dict:
        """Phase-parity + top-up dispatch (pre-2026-08 production behaviour)."""
        out = self.recommend_pumps(combo_ids)
        fresh = dispatch_chpp_for_flow(combo_ids, chw_flow_lps, max_hz)
        if fresh is None:
            out.update({"chpp": [], "chpp_kw": 0.0, "hz": 0.0, "cap_lps": 0.0})
            self.prev_chpp = []
            self.chpp_held = 0
            return out
        last = list(self.prev_chpp)
        last_cap = sum(CHPP_MAXFLOW[p] for p in last) if last else 0.0
        last_kw = sum(CHPP_KW[p] for p in last) if last else float("inf")
        need: dict[str, int] = {}
        for u in combo_ids:
            ph = str(u).split("-")[0]
            need[ph] = need.get(ph, 0) + 1
        last_phases = {p.split("-")[0] for p in last}
        last_phase_ok = bool(last) and last_phases <= set(need) and all(
            sum(1 for p in last if p.split("-")[0] == ph) >= n
            for ph, n in need.items()
        )
        last_ok = last_phase_ok and last_cap + 1e-9 >= float(chw_flow_lps)
        if last_ok and self.p_dwell > 0 and self.chpp_held < self.p_dwell:
            pick, pick_kw, held = last, last_kw, self.chpp_held + 1
            hz = fresh["hz"]
        elif last_ok and self.p_hyst > 0 and last_kw <= fresh["chpp_kw"] * (1.0 + self.p_hyst):
            pick, pick_kw, held = last, last_kw, self.chpp_held + 1
            hz = fresh["hz"]
        else:
            pick, pick_kw = list(fresh["chpp"]), float(fresh["chpp_kw"])
            held = self.chpp_held + 1 if set(pick) == set(last) else 1
            hz = float(fresh["hz"])
        self.prev_chpp = list(pick)
        self.chpp_held = held
        out["chpp"] = sorted(pick)
        out["chpp_kw"] = float(pick_kw)
        out["hz"] = float(hz)
        out["cap_lps"] = float(sum(CHPP_MAXFLOW[p] for p in pick))
        return out

    def _canon(self, ids) -> tuple[str, ...]:
        fs = frozenset(str(x) for x in (ids or []) if x)
        if not fs:
            return ()
        j = self.pump_idx_of.get(fs)
        if j is not None:
            return self.combos[j]
        return tuple(u for u in self.have if u in fs)

    def export_state(self) -> dict:
        """Everything a rolling-horizon unroll mutates, so it can be restored."""
        return {
            "combo": list(self.prev),
            "held": int(self.held),
            "combo_since": self.combo_since,
            "target": list(self.committed),
            "challenger": list(self._target_challenger),
            "challenger_n": int(self._target_challenger_n),
            "daily_day": self._daily_day,
            "daily_peak_h": self._daily_peak_h,
            "daily_trough_h": self._daily_trough_h,
            "daily_leg": self._daily_leg,
            "daily_scheduled_n_state": self._daily_scheduled_n_state,
            "chpp": list(self.prev_chpp),
            "chpp_held": int(self.chpp_held),
            "cp": list(self.prev_cp),
            "ct": list(self.prev_ct),
            "pump_start": dict(self.pump_start),
            "pump_stop": dict(self.pump_stop),
            "chiller_start": dict(self.chiller_start),
            "chiller_stop": dict(self.chiller_stop),
            "cp_start": dict(self.cp_start),
            "cp_stop": dict(self.cp_stop),
            "ct_start": dict(self.ct_start),
            "ct_stop": dict(self.ct_stop),
            "clocks": {"hour_t": int(self.hour_t), "pump_t": int(self.pump_t),
                       "cp_t": int(self.cp_t), "ct_t": int(self.ct_t)},
            "last_measured_q_kwr": self.last_measured_q_kwr,
        }

    def apply_state(
        self,
        combo=None,
        held: int = 0,
        chpp=None,
        chpp_held: int = 0,
        cp=None,
        ct=None,
        pump_start=None,
        pump_stop=None,
        chiller_start=None,
        chiller_stop=None,
        cp_start=None,
        cp_stop=None,
        ct_start=None,
        ct_stop=None,
        clocks=None,
        target=None,
        challenger=None,
        challenger_n: int = 0,
        last_measured_q_kwr=None,
        daily_day: str = "",
        daily_peak_h=None,
        daily_trough_h=None,
        daily_leg: str = "",
        daily_scheduled_n_state=None,
        combo_since=None,
    ) -> None:
        """Restore state after a restart, or after a speculative unroll."""
        # prev is always restored (an empty combo is meaningful: nothing on)
        self.prev = self._canon(combo) if combo is not None else ()
        self.held = int(held)
        self.combo_since = str(combo_since) if combo_since else None
        self.prev_chpp = [str(x) for x in (chpp or []) if x]
        self.chpp_held = int(chpp_held)
        self.prev_cp = [str(x) for x in (cp or []) if x]
        self.prev_ct = [str(x) for x in (ct or []) if x]
        for attr, val in (("pump_start", pump_start), ("pump_stop", pump_stop),
                          ("chiller_start", chiller_start), ("chiller_stop", chiller_stop),
                          ("cp_start", cp_start), ("cp_stop", cp_stop),
                          ("ct_start", ct_start), ("ct_stop", ct_stop)):
            setattr(self, attr, {str(k): int(v) for k, v in dict(val or {}).items()})
        for k, v in dict(clocks or {}).items():
            if hasattr(self, k):
                setattr(self, k, int(v))
        if target is not None:
            self.committed = self._canon(target)
        if challenger is not None:
            self._target_challenger = self._canon(challenger)
            self._target_challenger_n = int(challenger_n or 0)
        self._daily_day = str(daily_day or "")
        self._daily_peak_h = (
            int(daily_peak_h) if daily_peak_h is not None else None
        )
        self._daily_trough_h = (
            int(daily_trough_h) if daily_trough_h is not None else None
        )
        self._daily_leg = str(daily_leg or "")
        self._daily_scheduled_n_state = (
            int(daily_scheduled_n_state)
            if daily_scheduled_n_state is not None else None
        )
        if last_measured_q_kwr is not None:
            self.update_demand_feedback(last_measured_q_kwr)

    def update_demand_feedback(self, q_kwr) -> None:
        """Store the last completed-hour plant Q for the shrink safety guard."""
        try:
            q = float(q_kwr)
        except (TypeError, ValueError):
            return
        if np.isfinite(q) and q > 0:
            self.last_measured_q_kwr = q

    def _stamp(self, now) -> str | None:
        if now is None:
            return None
        try:
            import pandas as pd
            return pd.Timestamp(now).isoformat()
        except Exception:
            return None

    def _held_hours(self, now) -> float:
        """Hours since this combo was committed. Falls back to the job count."""
        if self.combo_since and now is not None:
            try:
                import pandas as pd
                age = (
                    pd.Timestamp(now) - pd.Timestamp(self.combo_since)
                ).total_seconds() / 3600.0
                if age >= 0:
                    return float(age)
            except Exception:
                pass
        return float(self.held)

    def commit(self, combo: list[str], now=None) -> None:
        t = self._canon(combo)
        self.hour_t += 1
        new = frozenset(t)
        old = frozenset(self.prev)
        for u in new - old:
            self.chiller_start[u] = self.hour_t
            self.chiller_stop.pop(u, None)
        for u in old - new:
            self.chiller_stop[u] = self.hour_t
            self.chiller_start.pop(u, None)
        if t != self.prev:
            self.held = 1
            self.combo_since = self._stamp(now)
        else:
            self.held += 1
            if self.combo_since is None:
                self.combo_since = self._stamp(now)
        self.prev = t

    def _load_table_median(self) -> dict:
        """Meter/prediction ratios on steady hours, for the load-band median.

        Each later pick multiplies the base curve by the median of the last
        10 earlier hours within 8 load points. Fewer than 4 hours leaves
        that load unchanged. Set NP_MPC_TABLE_MEDIAN=0 to keep the raw curve.
        """
        import pandas as pd
        root = Path(os.getenv("NP_DATA_ROOT", r"C:\PM\Data\NP Dataset")) / "chiller"
        ev_path = root / "NP Chiller Evaluation.csv"
        pw_path = root / "NP WCC Power.csv"
        if not ev_path.is_file() or not pw_path.is_file():
            print(f"[MPC] table median off, no plant CSVs in {root}")
            return {}
        dual = {"2-3", "2-5", "2-6", "2-7", "2-8"}
        ev = pd.read_csv(ev_path, index_col=0, parse_dates=True).resample("1h").mean()
        pw = pd.read_csv(pw_path, index_col=0, parse_dates=True).resample("1h").mean()
        on_cols = {}
        series = {}
        for uid, cap in ANNEX.items():
            q = pd.to_numeric(ev.get(f"NP Chiller Evaluation WCC-N-{uid} Cooling Supply"), errors="coerce")
            tc = pd.to_numeric(ev.get(f"NP Chiller Evaluation WCC-N-{uid} CDW Entering Temp"), errors="coerce")
            if q is None or tc is None:
                continue
            if uid in dual:
                m1 = pd.to_numeric(pw.get(f"NP WCC Power WCC-N-{uid} Power (Motor 1)"), errors="coerce")
                m2 = pd.to_numeric(pw.get(f"NP WCC Power WCC-N-{uid} Power (Motor 2)"), errors="coerce")
                if m1 is None or m2 is None:
                    continue
                p = m1.fillna(0) + m2.fillna(0)
            else:
                p = pd.to_numeric(pw.get(f"NP WCC Power WCC-N-{uid} Power"), errors="coerce")
                if p is None:
                    continue
            on_cols[uid] = ((q > 50) & (p > 10)).fillna(False)
            series[uid] = (q, tc, p, float(cap))
        if not on_cols:
            return {}
        on = pd.DataFrame(on_cols).fillna(False)
        full = pd.date_range(on.index.min(), on.index.max(), freq="h")
        aligned = on.reindex(full, fill_value=False).astype(bool)
        changed = aligned.ne(aligned.shift(1, fill_value=False)).any(axis=1)
        changed |= aligned.ne(aligned.shift(-1, fill_value=False)).any(axis=1)
        bad = set(aligned.index[changed])
        out = {}
        for uid, grid in self.models.items():
            if uid not in series:
                continue
            q, tc, p, cap = series[uid]
            on_u = on_cols[uid].fillna(False).astype(bool)
            gap = on_u.index.to_series().diff().gt(pd.Timedelta(hours=1)).fillna(True)
            new = gap | (on_u & ~on_u.shift(1, fill_value=False))
            keep = pd.Series(False, index=on_u.index)
            for _, grp in on_u.groupby(new.cumsum()):
                g = grp[grp]
                if len(g) >= 3:
                    keep.loc[g.index[1:-1]] = True
            keep = keep & ~q.index.isin(bad) & q.notna() & p.notna() & (p > 30)
            if int(keep.sum()) < 4:
                continue
            qq, pp, tt = q[keep], p[keep], tc[keep]
            pred = np.asarray(grid.predict(np.column_stack([
                qq.to_numpy(), np.clip(tt.fillna(28).to_numpy(), 16, 34)
            ])), float)
            meter = pp.to_numpy()
            ratio = meter / pred
            ok = np.isfinite(ratio) & (pred > 1) & (meter > 20)
            if int(ok.sum()) < 4:
                continue
            load = qq.to_numpy() / cap * 100.0
            hls = root / f"NP Chiller High Level Status WCC-N-{uid}.csv"
            if hls.is_file():
                raw = pd.read_csv(hls, usecols=lambda c: c == "Timestamp" or "Motor Loading" in str(c))
                if raw.shape[1] > 1:
                    raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
                    raw = raw.dropna(subset=["Timestamp"]).set_index("Timestamp")
                    cols = [c for c in raw.columns if "Motor Loading" in str(c)]
                    fla = pd.concat(
                        [pd.to_numeric(raw[c], errors="coerce") for c in cols], axis=1
                    ).mean(axis=1).resample("1h").mean().reindex(qq.index).to_numpy()
                    if np.isfinite(fla).sum() >= 8:
                        load = np.where(np.isfinite(fla), fla, load)
            out[uid] = (qq.index.to_numpy()[ok], load[ok], ratio[ok])
            print(f"[MPC] table median {uid}: {int(ok.sum())} h")
        return out

    def _apply_table_median(self, now) -> None:
        if not self._median_hist:
            return
        import pandas as pd
        ts = np.datetime64(pd.Timestamp(now if now is not None else "now"))
        for uid, grid in self.models.items():
            rec = self._median_hist.get(uid)
            base = getattr(grid, "_p_base", None)
            if rec is None or base is None:
                continue
            times, load, ratio = rec
            n = int(np.searchsorted(times, ts, side="left"))
            pct = grid._g / float(self.annex[uid]) * 100.0
            sc = np.ones(len(pct), dtype=float)
            if n > 0:
                near = np.abs(load[:n, None] - pct[None, :]) <= 8.0
                idx = np.arange(n)
                for j in range(len(pct)):
                    sel = idx[near[:, j]]
                    if len(sel) >= 4:
                        sc[j] = float(np.median(ratio[:n][sel[-10:]]))
            grid._p[:] = base * sc[None, :]
        self._invalidate_score_cache()

    def pick(self, q_window, flow_window=None, tci_window=None,
             wb_window=None, sea_window=None, capacity_q0=None,
             capacity_flow0=None, now=None, daily_q_template=None,
             daily_flow_template=None):
        if self._median_on:
            self._apply_table_median(now)
        cands = self.candidates(q_window, top_n=1, flow_window=flow_window,
                                tci_window=tci_window, wb_window=wb_window,
                                sea_window=sea_window,
                                capacity_q0=capacity_q0,
                                capacity_flow0=capacity_flow0, now=now,
                                daily_q_template=daily_q_template,
                                daily_flow_template=daily_flow_template)
        if not cands:
            self.held = 0
            self.combo_since = None
            return [], {"reason": "no_feasible_combo"}
        combo, info = cands[0]
        self.commit(combo, now=now)
        return combo, info

    def _invalidate_score_cache(self) -> None:
        self._score_cache.clear()
        self._vec_cache.clear()
        self._vec_raw.clear()

    def _apply_cal_scales(self) -> None:
        if self.cal is None:
            return
        for uid, g in self.models.items():
            g.scale = float(self.cal.scale(uid))
        self._invalidate_score_cache()

    def update_meter_feedback(self, readings, ts=None) -> None:
        """Causal meter update. Call AFTER pick, with this hour's realized q,p,tci.

        ``readings``: {uid: (q_kWr, p_kW, tci_C)}. Missing/offline units skipped.
        Scale used for the NEXT hour only. No-op if the calibrator failed to load.
        """
        if self.cal is None or not readings:
            return
        if ts is None:
            ts = np.datetime64("now", "s")
        for uid, rec in readings.items():
            if uid not in self.models:
                continue
            try:
                q, p_m, tci = rec
            except (TypeError, ValueError):
                continue
            q = float(q)
            p_m = float(p_m)
            tci = float(tci) if tci is not None else float("nan")
            if not np.isfinite(p_m) or p_m < 80 or not np.isfinite(q) or q < 200:
                continue
            g = self.models[uid]
            old = float(getattr(g, "scale", 1.0) or 1.0)
            g.scale = 1.0
            p_hat = float(g.predict([[q, tci]])[0])
            g.scale = old
            if not np.isfinite(p_hat) or p_hat <= 1.0:
                continue
            self.cal.update(uid, ts, p_m, p_hat)
        self._apply_cal_scales()

    def save_power_cal(self, path=None):
        if self.cal is None:
            return None
        return self.cal.save(path)

    def reset(self) -> None:
        self.prev = ()
        self.held = 0
        self.combo_since = None
        self.prev_chpp = []
        self.chpp_held = 0
        self.pump_start = {}
        self.pump_stop = {}
        self.chiller_start = {}
        self.chiller_stop = {}
        self.committed = ()
        self._target_challenger = ()
        self._target_challenger_n = 0
        self.prev_cp = []
        self.prev_ct = []
        self.cp_start = {}
        self.cp_stop = {}
        self.ct_start = {}
        self.ct_stop = {}
        # EWMA is plant state, not combo hysteresis. A time-gap reset must
        # not throw away the residual correction.
