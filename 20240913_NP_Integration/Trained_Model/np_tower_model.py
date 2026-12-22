"""NP cooling-tower thermal model: predict condenser supply temperature.

    tci = wetbulb + approach(n_ct, per_cell_heat) + wb_slope * (wetbulb - wb_ref)

Fitted on 4,659 fully-metered hours (2026-02..2026-08) against the plant
``condens_supply`` meter: MAE 1.13 K, winter bias +0.24 K, summer -0.40 K.
The approach rises with per-cell heat rejection and falls with cell count;
the wetbulb term captures the VFD fans speeding up at high wetbulb
(cells draw 30 kW mean vs 60 kW max).

This closes the MPC loop for live operation, where the future condenser
temperature is unknown: the picker stages towers with the CT policy, and
this model turns (staging, load, weather) into the temperature the chiller
grids are evaluated at.

Env knobs:
  NP_MPC_CT_COUPLING=1   (default) allow the picker to use this model
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

CURVES_PATH = Path(__file__).resolve().parent / "np_tower_curves.json"


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


class TowerModel:
    """Binned-median approach curves per tower count; stateless."""

    def __init__(self, path: Path | None = None):
        p = Path(path) if path else CURVES_PATH
        self.ok = False
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            self.wb_slope = float(payload.get("wb_slope", 0.0))
            self.wb_ref = float(payload.get("wb_ref", 20.0))
            self.curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for k, v in (payload.get("by_n_ct") or {}).items():
                xs = np.asarray(v.get("per_cell_kw") or [], float)
                ys = np.asarray(v.get("approach_k") or [], float)
                if len(xs) >= 2:
                    self.curves[int(k)] = (xs, ys)
            self.ok = bool(self.curves)
        except Exception as e:
            print(f"[TOWER] curves unavailable ({e}); no tci coupling")
            self.curves = {}
        if self.ok:
            self._n_min = min(self.curves)
            self._n_max = max(self.curves)
            print(f"[TOWER] curves loaded n_ct={self._n_min}..{self._n_max} "
                  f"wb_slope={self.wb_slope:+.3f} K/K")

    def approach(self, n_ct, per_cell_kw, wetbulb: float):
        """Vectorised approach temperature [K]. NaN where n_ct < 1."""
        n = np.asarray(n_ct, dtype=float)
        x = np.asarray(per_cell_kw, dtype=float)
        out = np.full(np.broadcast(n, x).shape, np.nan)
        n_b = np.broadcast_to(n, out.shape)
        x_b = np.broadcast_to(x, out.shape)
        for nc in np.unique(n_b[np.isfinite(n_b) & (n_b >= 1)]):
            k = int(min(max(int(nc), self._n_min), self._n_max))
            xs, ys = self.curves[k]
            sel = n_b == nc
            out[sel] = np.interp(x_b[sel], xs, ys)
        return out + self.wb_slope * (float(wetbulb) - self.wb_ref)

    def tci(self, n_ct, heat_kw, wetbulb: float):
        """Condenser supply temperature given cell count and tower-loop heat."""
        n = np.asarray(n_ct, dtype=float)
        per_cell = np.asarray(heat_kw, dtype=float) / np.maximum(n, 1.0)
        t = float(wetbulb) + self.approach(n, per_cell, wetbulb)
        return np.where(n >= 1, t, np.nan)


_ENGINE: TowerModel | None = None
_ENGINE_FAILED = False


def get_engine(path: Path | None = None) -> TowerModel | None:
    """Lazy singleton; None means no condenser-temperature coupling."""
    global _ENGINE, _ENGINE_FAILED
    if not _flag("NP_MPC_CT_COUPLING", "1"):
        return None
    if _ENGINE is not None or _ENGINE_FAILED:
        return _ENGINE
    try:
        e = TowerModel(path)
        _ENGINE = e if e.ok else None
        _ENGINE_FAILED = _ENGINE is None
    except Exception as e:
        _ENGINE_FAILED = True
        print(f"[TOWER] init failed ({e}); no tci coupling")
        _ENGINE = None
    return _ENGINE
