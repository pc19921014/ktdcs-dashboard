"""NP CP (condenser pumps) and CT (cooling towers) staging dispatcher.

Both machine groups have no MPC dispatch today: the picker emits only the
chiller combo and CHPP, and CP/CT were drawn as a phase-parity guess. This
module turns them into real staging decisions, learned from the plant:

  CP  only runs while a tower-cooled chiller runs (measured: P(any tower
      chiller on | CP-x on) = 1.00 for all 12 CP), is not bound to its own
      chiller (CP-2-3 is the busiest at 1869 h while chiller 2-3 is
      seawater-cooled), and draws ~60 kW per running pump.
      -> target count = covering condenser flow, then +1 spare
         (operator median n_CP = n_tower + 1). IDs are not pinned.

      CT  fan law (default): airflow ∝ f, power ∝ P42 × (f/42)³.
      Same heat at more cells and lower frequency is always cheaper until
      f hits Min Hz. n* = ceil(Q / (Hmax * fmin/fmax)), all cells at the
      same f. NDCS sheet: 30-42 Hz, 5231 kWr. P42 is the meter anchor, not
      the 75 kW nameplate.
      2-11/2-12/2-13 power tags are dead; they stay in the pool (Hz ON)
      and take the median anchor so a staged cell is not free.
      NP_MPC_CT_FANLAW=0 restores the old operator count/kW curves.

Which specific units: the operator's measured duty order
(``np_cpct_policy.json``), with units already running kept first so a change
costs the fewest starts. A minimum-run lock plus a slack band around the
target keep the set from chattering.

Env knobs:
  NP_MPC_CPCT_MODEL=policy|parity   (default policy; parity = old behaviour)
  NP_MPC_CPCT_MINRUN=2              per-unit minimum run / off hours
  NP_MPC_CPCT_CT_BAND=2             towers may stay on up to this many above target
  NP_MPC_CPCT_CP_BAND=0             condenser pumps have no spare capacity
  NP_MPC_CT_FANLAW=1                cube-law N/f (0 = operator count curve)
  NP_MPC_CT_FMIN / FMAX / HMAX / NMIN
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

POLICY_PATH = Path(__file__).resolve().parent / "np_cpct_policy.json"


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


CP_REF_HZ = 38.0        # typical running speed; the cost is compared there

# Condenser-water flow each chiller needs (NDCS boundarySetting sheet "Chiller").
COND_FLOW = {"1-1": 252.0, "1-2": 252.0, "1-3": 81.0, "1-4": 81.0,
             "2-1": 400.0, "2-2": 501.0, "2-3": 800.0, "2-4": 503.0,
             "2-5": 1006.0, "2-6": 1006.0, "2-7": 800.0, "2-8": 800.0}
# Pump capacity (NDCS sheet "CP", Max Flow Rate).
CP_CAP_LPS = {"1-1": 252.0, "1-2": 252.0, "1-3": 81.0, "1-4": 81.0,
              "2-1": 501.0, "2-2": 501.0, "2-3": 503.0, "2-4": 503.0,
              "2-5": 503.0, "2-6": 503.0, "2-7": 503.0, "2-8": 503.0}
SEA_UNITS = {"2-1", "2-3", "2-7", "2-8"}
# 2025 operator hours, heat-balance median: 112.4 L/s and 5.6 kW per MW.
# 126 and 7.5 matched tower-only hours and over-predicted the full set.
TOWER_LPS_PER_MW = 112.4
CP_KW_PER_MW = 5.6


def tower_flow_from_cooling(q_kw: float) -> float:
    if not np.isfinite(q_kw) or q_kw <= 0:
        return 0.0
    return TOWER_LPS_PER_MW * float(q_kw) / 1000.0


def cp_kw_from_cooling(q_kw: float) -> float:
    if not np.isfinite(q_kw) or q_kw <= 0:
        return 0.0
    return CP_KW_PER_MW * float(q_kw) / 1000.0

# Electrical kW at 42 Hz. Least squares on 2026-01-01 onward only,
# hours with Hz >= 30 and meter > 5 kW. Nameplate 75 kW is not used.
# 2-11/2-12/2-13 have no power meter; 57.0 is the median of the fitted cells.
CT_P42 = {
    "1-1": 50.6, "1-2": 53.6, "1-3": 51.7,
    "2-1": 53.9, "2-2": 53.4, "2-3": 57.0, "2-4": 52.9,
    "2-5": 57.4, "2-6": 57.6, "2-7": 58.9, "2-8": 57.1,
    "2-9": 56.7, "2-10": 59.1,
    "2-11": 57.0, "2-12": 57.0, "2-13": 57.0,
    "2-14": 57.2, "2-15": 57.4,
}


def _ct_short(unit) -> str:
    s = str(unit).replace("_", "-")
    parts = s.split("-")
    return "-".join(parts[-2:]) if len(parts) >= 2 else s


def _interp(curve: dict, x: float) -> float:
    xs = curve.get("x") or []
    ys = curve.get("y") or []
    if not xs or not ys:
        return float("nan")
    return float(np.interp(float(x), np.asarray(xs, float), np.asarray(ys, float)))


def _cp_at(curve, hz: float) -> float:
    """Measured CP power at a speed, from the calibrated P(Hz) table."""
    if not curve:
        return float("nan")
    xs, ys = curve
    return float(np.interp(float(hz), xs, ys))


class CpCtDispatch:
    """Stateless policy + pure helper functions; the caller owns run/off state."""

    def __init__(self, path: Path | None = None):
        p = Path(path) if path else POLICY_PATH
        self.ok = False
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[CPCT] policy unavailable ({e}); CP/CT stay parity-derived")
            payload = None
        self.minrun = int(os.getenv("NP_MPC_CPCT_MINRUN", "2"))
        self.ct_fanlaw = _flag("NP_MPC_CT_FANLAW", "1")
        self.ct_fmin = float(os.getenv("NP_MPC_CT_FMIN", "30"))
        self.ct_fmax = float(os.getenv("NP_MPC_CT_FMAX", "42"))
        self.ct_hmax = float(os.getenv("NP_MPC_CT_HMAX", "5231"))
        self.ct_nmin = int(os.getenv("NP_MPC_CT_NMIN", "2"))
        self.ct_band = float(os.getenv(
            "NP_MPC_CPCT_CT_BAND", "0" if self.ct_fanlaw else "1"))
        self.cp_band = float(os.getenv("NP_MPC_CPCT_CP_BAND", "0"))
        self.cp_spare = int(os.getenv("NP_MPC_CP_SPARE", "1"))
        if payload:
            cp = payload.get("cp", {})
            ct = payload.get("ct", {})
            self.cp_order = [u for u in cp.get("preference", []) if u not in set(cp.get("never", []))]
            self.ct_order = [u for u in ct.get("preference", []) if u not in set(ct.get("never", []))]
            self.cp_never = list(cp.get("never", []))
            self.ct_never = list(ct.get("never", []))
            self.cp_kw = float(cp.get("kw_per_pump", 60.0))
            self.cp_rated = {str(k): float(v)
                             for k, v in (cp.get("rated_kw") or {}).items()}
            self.cp_curves: dict = {}
            self.cp_lps = {str(k): float(v)
                           for k, v in (cp.get("rated_lps") or {}).items()}
            # Measured P(Hz) beats the nameplate: these pumps run 30-50 Hz, so
            # the full-speed rating over-states the real draw by 1.5-2.4x.
            try:
                cv = json.loads((POLICY_PATH.parent / "np_cp_curves.json")
                                .read_text(encoding="utf-8"))
                for u, c in (cv.get("units") or {}).items():
                    if c.get("hz"):
                        self.cp_curves[u] = (np.asarray(c["hz"], float),
                                             np.asarray(c["kw"], float))
            except Exception as e:
                print(f"[CPCT] measured CP curves unavailable ({e}); nameplate only")
            # reorder the preference list by MEASURED cost per L/s
            if self.cp_curves and self.cp_lps:
                def _cost(u: str) -> float:
                    v = _cp_at(self.cp_curves.get(u), CP_REF_HZ)
                    if not np.isfinite(v):
                        v = self.cp_rated.get(u, self.cp_kw)
                    return v / max(self.cp_lps.get(u, 1.0), 1.0)
                self.cp_order = sorted(self.cp_order, key=_cost)
            self.ct_count_curve = ct.get("count_curve", {})
            self.ct_kw_curve = ct.get("kw_per_cell_curve", {})
            self.ok = bool(self.cp_order and self.ct_order)
        if not self.ok:
            self.cp_order, self.ct_order = [], []
            self.cp_kw = 60.0
            self.cp_rated = {}
            self.cp_curves = {}
            self.cp_lps = {}
            self.ct_count_curve, self.ct_kw_curve = {}, {}
        print(f"[CPCT] policy={'loaded' if self.ok else 'MISSING'} "
              f"cp_units={len(self.cp_order)} ct_units={len(self.ct_order)} "
              f"minrun={self.minrun} ct_band={self.ct_band} "
              f"fanlaw={int(self.ct_fanlaw)} "
              f"f={self.ct_fmin:.0f}..{self.ct_fmax:.0f}Hz")

    # ------------------------------------------------------------------ targets
    def cp_demand(self, combo) -> float:
        """Condenser-water flow the tower-cooled chillers in this combo need.

        Seawater machines reject heat overboard and take no condenser pump.
        A CP delivers roughly half a big chiller's demand, so this is what
        decides the pump count - one pump per chiller is wrong.
        """
        return float(sum(COND_FLOW.get(u, 0.0) for u in (combo or ())
                         if u not in SEA_UNITS))

    def _cp_next(self, cands, remain: float, share: float = 0.0) -> str | None:
        """Next pump: match leftover / fair-share flow. IDs are not pinned."""
        if not cands:
            return None
        need = max(float(remain), 0.0)
        target = float(share) if share and share > 0 else need
        floor = min(need, target) if target > 0 else need

        def key(u):
            cap = CP_CAP_LPS.get(u, 0.0)
            return (0 if cap + 1e-9 >= floor else 1,
                    abs(cap - target),
                    self.cp_order.index(u) if u in self.cp_order else 99, u)

        return min(cands, key=key)

    def _cp_cover(self, demand_lps: float, locked_on=(),
                  locked_off=(), n_target: int = 0) -> frozenset:
        """Cover condenser flow, then pad to operator n (n_tower+1). IDs free."""
        if not self.ok or demand_lps <= 0:
            return frozenset()
        off = frozenset(locked_off or ())
        must = [u for u in self.cp_order if u in frozenset(locked_on or ()) and u not in off]
        for u in locked_on or ():
            if u not in must and u not in off:
                must.append(u)
        pick = list(must)
        cap = sum(CP_CAP_LPS.get(u, 0.0) for u in pick)
        pool = [u for u in self.cp_order if u not in off]
        max_cap = max((CP_CAP_LPS.get(u, 0.0) for u in pool), default=0.0)
        n_min = int(np.ceil(demand_lps / max_cap - 1e-12)) if max_cap else 0
        want_n = max(int(n_target or 0), n_min)
        if want_n < 2 and demand_lps > 0 and self.cp_spare:
            want_n = 2
        n_tower = max(want_n - max(0, self.cp_spare), 1)
        size = min(max_cap, demand_lps / n_tower) if n_tower else max_cap
        while cap + 1e-9 < demand_lps or len(pick) < want_n:
            u = self._cp_next([x for x in pool if x not in pick],
                              demand_lps - cap, share=size)
            if u is None:
                break
            pick.append(u)
            cap += CP_CAP_LPS.get(u, 0.0)
        want_n = max(want_n, len(pick))
        must_set = frozenset(must)
        for u in sorted(pick, key=lambda x: (CP_CAP_LPS.get(x, 0.0), x)):
            if u in must_set:
                continue
            c = CP_CAP_LPS.get(u, 0.0)
            if len(pick) > want_n and cap - c >= demand_lps:
                pick.remove(u)
                cap -= c
        return frozenset(pick)

    def _cp_path_step(self, prev: frozenset, want: frozenset,
                      demand_lps: float, locked_on=(),
                      locked_off=()) -> frozenset:
        """One chiller-style step toward ``want``: +1 or −1, never both.

        If +1 still leaves condenser flow short, jump to the covering set
        (same override as a chiller path with no legal ±1).
        """
        off = frozenset(locked_off or ())
        must = frozenset(locked_on or ()) - off
        pick = [u for u in self.cp_order if u in prev and u not in off]
        for u in must:
            if u not in pick:
                pick.append(u)

        def _cap(units) -> float:
            return float(sum(CP_CAP_LPS.get(u, 0.0) for u in units))

        need = float(demand_lps)
        free = [u for u in self.cp_order if u not in pick and u not in off]
        if need > 0 and _cap(pick) + 1e-9 < need:
            u = self._cp_next(free, need - _cap(pick))
            if u:
                pick.append(u)
            if _cap(pick) + 1e-9 < need:
                for u in [x for x in free if x not in pick]:
                    pick.append(u)
                    if _cap(pick) + 1e-9 >= need:
                        break
            return frozenset(pick)
        if len(pick) < len(want) and free:
            typical = need / max(len(want), 1)
            u = self._cp_next(free, typical)
            if u:
                pick.append(u)
            return frozenset(pick)
        if len(pick) == len(want) and _cap(pick) + 1e-9 >= need:
            return frozenset(pick)

        extras = [u for u in reversed(self.cp_order)
                  if u in pick and u not in want and u not in must]
        if extras:
            u = extras[0]
            if need <= 0 or _cap(pick) - CP_CAP_LPS.get(u, 0.0) + 1e-9 >= need:
                pick.remove(u)
        return frozenset(pick)

    def cp_for_flow(self, demand_lps: float, prev=(), locked_on=(),
                    locked_off=(), n_target: int = 0) -> frozenset:
        """Covering set at operator n, approached ±1 per hour from ``prev``.

        Score calls this with empty ``prev`` and gets the target.
        Staging walks one step. ``locked_on`` is minimum run.
        """
        want = self._cp_cover(demand_lps, locked_on, locked_off,
                              n_target=n_target)
        prev_set = frozenset(u for u in (prev or ()) if u)
        if not prev_set:
            return want
        return self._cp_path_step(prev_set, want, demand_lps,
                                  locked_on, locked_off)

    def cp_target(self, n_tower_chillers: int) -> int:
        """Operator habit: one spare over the tower-chiller count."""
        n = max(0, int(n_tower_chillers))
        if n <= 0:
            return 0
        return n + max(0, self.cp_spare)

    def ct_fan_plan(self, load_kwr: float,
                    n_tower_chillers: int | None = None) -> tuple[int, float, float]:
        """Fan-law (n, Hz, total kW). Max N that still sits at f >= fmin.

        Heat per cell scales with frequency (airflow). Power is N × Pmax ×
        (f/fmax)³, all running cells at the same speed. Extra cells below
        fmin only burn min-power, so n stops there.
        """
        if n_tower_chillers is not None and n_tower_chillers <= 0:
            return 0, 0.0, 0.0
        if not np.isfinite(load_kwr) or load_kwr <= 0:
            return 0, 0.0, 0.0
        n_max = len(self.ct_order) if self.ok else 0
        if n_max <= 0:
            return 0, 0.0, 0.0
        fmin, fmax = self.ct_fmin, self.ct_fmax
        hmax = self.ct_hmax
        if fmax <= 0 or hmax <= 0:
            return 0, 0.0, 0.0
        h_at_min = hmax * (fmin / fmax)
        n = int(np.ceil(float(load_kwr) / max(h_at_min, 1e-9)))
        n = max(self.ct_nmin, min(n_max, n))
        return n, self.ct_hz_for(n, load_kwr), self.ct_kw_for(n, load_kwr)

    def ct_hz_for(self, n: int, load_kwr: float) -> float:
        if n <= 0 or not np.isfinite(load_kwr) or load_kwr <= 0:
            return 0.0
        f = self.ct_fmax * float(load_kwr) / (int(n) * self.ct_hmax)
        return float(min(self.ct_fmax, max(self.ct_fmin, f)))

    def ct_target(self, load_kwr: float, n_tower_chillers: int | None = None) -> int:
        """Towers staged on heat rejection.

        No tower-cooled chiller means nothing to reject: seawater-cooled
        machines dump their heat overboard, which is why the operator shows
        hours with the chillers on and zero towers.
        """
        if n_tower_chillers is not None and n_tower_chillers <= 0:
            return 0
        if not np.isfinite(load_kwr) or load_kwr <= 0:
            return 0
        if self.ct_fanlaw:
            return self.ct_fan_plan(load_kwr, n_tower_chillers)[0]
        v = _interp(self.ct_count_curve, load_kwr)
        if not np.isfinite(v):
            return 0
        return int(max(0, min(len(self.ct_order), round(v))))

    def cp_kw_for(self, units) -> float:
        """Condenser-pump power for a set of units, or for a count.

        The NDCS nameplate spans 30..250 kW, so a single flat number was wrong
        by up to 4x for 2-5..2-8. Given a collection the actual ratings are
        summed; given a bare count the cheapest units (which is what the
        dispatcher picks first) are used.
        """
        if isinstance(units, (int, np.integer)):
            n = max(0, int(units))
            picks = self.cp_order[:n]
        else:
            picks = list(units or ())
        tot = 0.0
        for u in picks:
            v = _cp_at(self.cp_curves.get(u), CP_REF_HZ)
            if not np.isfinite(v):
                v = self.cp_rated.get(u, self.cp_kw)
            tot += v
        return float(tot)

    def ct_kw_at(self, units, hz: float) -> float:
        """Sum of these cells at one speed. Each cell uses its own P42."""
        if not np.isfinite(hz) or hz <= 0 or self.ct_fmax <= 0:
            return 0.0
        scale = (float(hz) / self.ct_fmax) ** 3
        total = 0.0
        for u in units or ():
            p42 = CT_P42.get(_ct_short(u))
            if p42 is None:
                continue
            total += p42 * scale
        return float(total)

    def ct_kw_measured(self, hz_by_unit: dict) -> float:
        """Power of the operator's cells at their measured speeds."""
        total = 0.0
        for u, h in (hz_by_unit or {}).items():
            if h is None or not np.isfinite(h) or h <= 0:
                continue
            p42 = CT_P42.get(_ct_short(u))
            if p42 is None:
                continue
            total += p42 * (float(h) / self.ct_fmax) ** 3
        return float(total)

    def ct_kw_for(self, n: int, load_kwr: float) -> float:
        if n <= 0:
            return 0.0
        if self.ct_fanlaw:
            hz = self.ct_hz_for(n, load_kwr)
            return self.ct_kw_at(self.ct_order[:int(n)], hz)
        per = _interp(self.ct_kw_curve, load_kwr)
        if not np.isfinite(per):
            per = 35.0
        return float(per * int(n))

    def fill_ct_powers(self, ct_id_list, on_short, total_kw: float) -> list[float]:
        """Equal kW on the running cells; everyone else 0. Fan-law split."""
        names = list(ct_id_list or [])
        out = [0.0] * len(names)
        on = {str(u).replace("_", "-") for u in (on_short or ()) if u}
        if not on:
            return out
        want = set()
        for u in on:
            parts = u.split("-")
            want.add("-".join(parts[-2:]) if len(parts) >= 2 else u)
            want.add(u)
        idx = []
        for i, name in enumerate(names):
            s = str(name).replace("_", "-")
            parts = s.split("-")
            short = "-".join(parts[-2:]) if len(parts) >= 2 else s
            if short in want or s in want:
                idx.append(i)
        if not idx:
            return out
        weights = [CT_P42.get(_ct_short(names[i]), 0.0) for i in idx]
        wsum = float(sum(weights))
        if not total_kw or not np.isfinite(total_kw) or wsum <= 0:
            return out
        for i, w in zip(idx, weights):
            out[i] = float(total_kw) * w / wsum
        return out

    # ------------------------------------------------------------------ staging
    def _stage(self, order: list[str], target: int, prev: frozenset,
               locked_on: frozenset, locked_off: frozenset) -> frozenset:
        """Take ``target`` units, reusing the running ones and the duty order."""
        target = max(0, min(len(order), int(target)))
        keep = [u for u in order if u in prev and u not in locked_off]
        pick = list(keep[:target])
        for u in order:
            if len(pick) >= target:
                break
            if u in pick or u in locked_off:
                continue
            pick.append(u)
        # a unit inside its minimum run cannot be dropped
        for u in order:
            if u in locked_on and u not in pick:
                pick.append(u)
        return frozenset(pick)

    def stage(self, group: str, target: int, prev, locked_on, locked_off,
              band: float = 0.0) -> tuple[frozenset, bool]:
        """Return (set, changed). Holding is preferred inside the slack band.

        ``band`` lets a group sit above its target without a change: harmless
        for towers (spare cells only cost fan power, and losing them costs
        condensing temperature), never used for condenser pumps.
        """
        order = self.cp_order if group == "cp" else self.ct_order
        if not self.ok or not order:
            return frozenset(), False
        prev = frozenset(prev or ())
        target = max(0, min(len(order), int(target)))
        if prev:
            n = len(prev)
            if n == target or (target < n <= target + band):
                # keep what we have; still honour the locks
                if frozenset(locked_on or ()) <= prev and not (prev & frozenset(locked_off or ())):
                    return prev, False
        pick = self._stage(order, target, prev, frozenset(locked_on or ()),
                           frozenset(locked_off or ()))
        return pick, pick != prev


_ENGINE: CpCtDispatch | None = None
_ENGINE_FAILED = False


def get_engine(path: Path | None = None) -> CpCtDispatch | None:
    """Lazy singleton; None means keep the old parity derivation."""
    global _ENGINE, _ENGINE_FAILED
    if not _flag("NP_MPC_CPCT_MODEL", "policy"):
        return None
    if _ENGINE is not None or _ENGINE_FAILED:
        return _ENGINE
    try:
        e = CpCtDispatch(path)
        _ENGINE = e if e.ok else None
        _ENGINE_FAILED = _ENGINE is None
    except Exception as e:
        _ENGINE_FAILED = True
        print(f"[CPCT] init failed ({e}); CP/CT stay parity-derived")
        _ENGINE = None
    return _ENGINE
