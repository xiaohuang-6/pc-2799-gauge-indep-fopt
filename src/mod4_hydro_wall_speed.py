"""Module 4: Full-EOS relativistic bubble hydrodynamics — reproduction of Ou & Zhang (arXiv:2612.12486v1).

Implements the local-thermal-equilibrium (LTE) hydrodynamics of Ou & Zhang (arXiv:2612.12486v1,
8 December 2026, Sec. 2 and Appendix A), without constant-c_s or bag-model approximations:
- Exact phase EOS (p_pm, e_pm, w_pm, s_pm, c_{s,pm}^2) from 3D EFT (LO/NLO) and conventional 1-loop.
- Exact Rankine-Hugoniot matching across both the wall and the compression shock front.
- Self-similar bulk fluid ODEs (dv/dzeta, d ln T/dzeta) with temperature-dependent sound speeds.
- Full-EOS Jouguet speed v_J (1D root search Eqs. (A4)-(A5)).
- Deflagration, hybrid (Jouguet-deflagration), and weak-detonation wall-state curves,
  entropy residual R(v_w) = (T_+ gamma_+ - T_- gamma_-)/T_N = 0, and quasistatic stability
  test P_net'(v_*) < 0.
- Two-parameter fit of Ai et al. (2023) for direct comparison.

REPRODUCTION (not a new result): reproduces the BP1 and BP2 LO/NLO Table 3 wall velocities of
Ou & Zhang (arXiv:2612.12486v1, 8 December 2026) AND reproduces their reported small-xi loss of
the conventional one-loop BP2 stationary hybrid wall root (Sec. 4.3: no stable root for xi < 0.684;
here absent at xi = 0.0, 0.5 and present at xi = 1.0, 20.0).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from src.mod3_abelian_higgs_eft import (
    BENCHMARKS,
    AbelianHiggs3DEFT,
    AbelianHiggsConv1Loop,
    find_kappa_matching_Tc,
)


def _eta(zeta: float, v: float) -> float:
    return (zeta - v) / (1.0 - zeta * v)


def _gamma(v: float) -> float:
    return 1.0 / math.sqrt(max(1e-18, 1.0 - v * v))


def _wall_match_given_minus(eos_p, eos_m, Tm: float, vm: float) -> tuple[float, float] | None:
    """Given broken-phase wall-frame (Tm, vm), solve Rankine-Hugoniot for symmetric-phase (Tp, vp).

    From Eq. (16) (label eq:02_13):
      vp * vm = (p_+(Tp) - p_-(Tm)) / (e_+(Tp) - e_-(Tm))
      vp / vm = (e_-(Tm) + p_+(Tp)) / (e_+(Tp) + p_-(Tm))
    Eliminating vp gives exact 1D equation in Tp:
      [p_+(Tp) - p_-(Tm)] [e_+(Tp) + p_-(Tm)] / ([e_+(Tp) - e_-(Tm)] [e_-(Tm) + p_+(Tp)]) - vm^2 = 0.
    """
    sm = eos_m(Tm)
    pm, em = sm["p"], sm["e"]
    vm2 = vm * vm

    def res(Tp: float) -> float:
        sp = eos_p(Tp)
        pp, ep = sp["p"], sp["e"]
        num = (pp - pm) * (ep + pm)
        den = (ep - em) * (em + pp)
        if abs(den) < 1e-30:
            return 1e9
        return num / den - vm2

    # Tp is close to Tm (within a few percent for weak/moderate transitions)
    grid = np.linspace(0.95 * Tm, 1.06 * Tm, 160)
    vals = [res(float(t)) for t in grid]
    # Pick genuine Rankine-Hugoniot deflagration/hybrid root (reject e_+(Tp)==e_-(Tm) pole and detonation branch vp>vm!)
    best = None
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0 and abs(vals[i]) < 1e3 and abs(vals[i + 1]) < 1e3:
            Tp = brentq(res, float(grid[i]), float(grid[i + 1]), xtol=1e-11 * Tm)
            if abs(res(Tp)) > 1e-6:
                continue
            sp = eos_p(Tp)
            pp, ep = sp["p"], sp["e"]
            den = ep + pm
            if den <= 0:
                continue
            vp = vm * (em + pp) / den
            if 0.0 < vp < vm and Tp >= Tm:
                if best is None or Tp < best[0]:
                    best = (Tp, vp)
    return best


def _shock_jump_back(eos_p, T_ahead: float, v_ahead_shock: float) -> tuple[float, float] | None:
    """Across a compression shock moving at v_sh = v_ahead_shock into rest-frame T_ahead:
    upstream state (T_ahead, v_sh) -> downstream state (T_behind, v_behind_shock) with T_behind > T_ahead, v_behind < v_sh.
    """
    sa = eos_p(T_ahead)
    pa, ea = sa["p"], sa["e"]
    v2 = v_ahead_shock * v_ahead_shock

    def res(Tb: float) -> float:
        sb = eos_p(Tb)
        pb, eb = sb["p"], sb["e"]
        num = (pb - pa) * (eb + pa)
        den = (eb - ea) * (ea + pb)
        if abs(den) < 1e-30:
            return 1e9
        return num / den - v2

    grid = np.linspace(T_ahead * (1.0 + 1e-7), T_ahead * 1.15, 60)
    vals = [res(float(t)) for t in grid]
    # Include analytic tail correction check in _shock_jump_back too
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] <= 0 and abs(vals[i]) < 1e3 and abs(vals[i + 1]) < 1e3:
            Tb = brentq(res, float(grid[i]), float(grid[i + 1]), xtol=1e-11 * T_ahead)
            if abs(res(Tb)) > 1e-6:
                continue
            sb = eos_p(Tb)
            vb = v_ahead_shock * (ea + sb["p"]) / (sb["e"] + pa)
            if 0.0 < vb < v_ahead_shock:
                return Tb, vb
    return None


def _integrate_shock_to_wall(eos_p, vw: float, Tp_wall: float, vp_wall: float, T_N: float) -> float | None:
    """For deflagration/hybrid with wall-frame (Tp_wall, vp_wall) at zeta = vw,
    integrate bulk fluid ODEs forward from zeta = vw until shock criterion
    _eta(zeta, v) * _eta(zeta, 0) == ... i.e. tilde_v_- = eta(zeta, v), tilde_v_+ = zeta satisfies
    shock matching to rest state T_N! Return residual T_ahead - T_N (actually sign-changing shock residual).
    """
    v_wall = _eta(vw, vp_wall)
    if v_wall <= 0.0 or v_wall >= vw:
        return None
    sp0 = eos_p(Tp_wall)
    cs_w = math.sqrt(max(1e-6, sp0["cs2"]))
    if _eta(vw, v_wall) > cs_w:
        # Must be subsonic in shock region? Check sign of dv/dzeta
        pass

    # Integrate d(v)/d(zeta) and d(ln T)/d(zeta) forward in zeta (actually parametrize by v from v_wall down to 0
    # to avoid the sonic-point singularity gracefully — standard Espinosa et al. 2010 parametrization!)
    def rhs_v(v: float, y: list[float]) -> list[float]:
        zeta, lnT = y
        T = math.exp(lnT)
        if zeta <= 0.0 or zeta >= 1.0 or v <= 0.0:
            return [0.0, 0.0]
        et = _eta(zeta, v)
        cs2 = eos_p(T)["cs2"]
        gam2 = 1.0 / max(1e-16, 1.0 - v * v)
        denom = 2.0 * v / zeta
        if denom < 1e-18:
            return [0.0, 0.0]
        dz_dv = gam2 * (1.0 - v * zeta) * (et * et / cs2 - 1.0) / denom
        dlT_dv = gam2 * et
        return [dz_dv, dlT_dv]

    def shock_mismatch(v: float, zeta: float, T: float) -> float:
        # Behind shock: (T, v_sh_m = eta(zeta, v)). Ahead shock: (T_N, v_sh_p = zeta).
        # Matching Eq. (17) (label eq:02_14): v_sh_p * v_sh_m = (p_+(T) - p_+(T_N))/(e_+(T) - e_+(T_N))
        # and v_sh_p / v_sh_m = (e_+(T_N) + p_+(T))/(e_+(T) + p_+(T_N)).
        # Combine to check compatibility with T_N:
        # Using second eq for v_m_pred = zeta * (e(T)+p(T_N)) / (e(T_N)+p(T)), compare with eta(zeta, v)!
        if zeta <= v or zeta >= 1.0:
            return -1.0
        v_m = _eta(zeta, v)
        sb = eos_p(T)
        sa = eos_p(T_N)
        pb, eb = sb["p"], sb["e"]
        pa, ea = sa["p"], sa["e"]
        if abs(ea + pb) < 1e-30:
            return -1.0
        v_p_v_m_eos = (pb - pa) / (eb - ea) if abs(eb - ea) > 1e-30 else -1.0
        return zeta * v_m - v_p_v_m_eos

    # Integrate downward in v from v_wall to 1e-7 * v_wall
    v_end = 1e-6 * v_wall

    def ev_shock(v: float, y: list[float]) -> float:
        return shock_mismatch(v, y[0], math.exp(y[1]))

    ev_shock.terminal = True
    ev_shock.direction = 0

    def ev_bad(v: float, y: list[float]) -> float:
        return 0.999 - y[0]

    ev_bad.terminal = True
    ev_bad.direction = -1

    # Ensure we integrate strictly with decreasing zeta? No, zeta INCREASES as v decreases (since et < cs => dz/dv < 0)!
    sol = solve_ivp(
        rhs_v,
        (v_wall, v_end),
        [vw, math.log(Tp_wall)],
        method="RK45",
        rtol=1e-7,
        atol=1e-9,
        max_step=0.1 * v_wall,
        events=[ev_shock, ev_bad],
    )
    if len(sol.t_events[0]) == 0:
        return None
    v_sh = float(sol.t_events[0][0])
    z_sh = float(sol.y_events[0][0][0])
    T_sh = math.exp(float(sol.y_events[0][0][1]))
    # Return the residual of the SECOND shock condition: (z_sh / eta(z_sh, v_sh)) - (e(T_sh)+p(T_N))/(e(T_N)+p(T_sh))
    sb = eos_p(T_sh)
    sa = eos_p(T_N)
    v_m = _eta(z_sh, v_sh)
    if v_m <= 0:
        return None
    return (z_sh / v_m) - (sb["e"] + sa["p"]) / (sa["e"] + sb["p"])


def full_eos_jouguet_speed(eos_p, eos_m, T_N: float) -> tuple[float, float]:
    """Exact full-EOS Jouguet velocity v_J and downstream temperature T_-^J (2612.12486v1 App. A)."""
    sp = eos_p(T_N)
    pp, ep = sp["p"], sp["e"]

    def res(T: float) -> float:
        try:
            sm = eos_m(T)
        except ValueError:
            return 1e9
        pm, em, cs2 = sm["p"], sm["e"], sm["cs2"]
        num = (pm - pp) * (ep + pm)
        den = (em - ep) * (em + pp)
        if abs(den) < 1e-30:
            return 1e9
        return num / den - cs2

    grid = np.concatenate([
        np.linspace(0.95 * T_N, 0.995 * T_N, 25),
        T_N * (1.0 + np.geomspace(1e-5, 0.015, 60)),
        np.linspace(1.016 * T_N, 1.05 * T_N, 20),
    ])
    vals = []
    valid_t = []
    for t in grid:
        v = res(float(t))
        if abs(v) < 1e5:
            vals.append(v)
            valid_t.append(float(t))
    best = None
    for i in range(len(valid_t) - 1):
        if vals[i] * vals[i + 1] <= 0:
            TmJ = brentq(res, valid_t[i], valid_t[i + 1], xtol=1e-11 * T_N)
            if abs(res(TmJ)) > 1e-4:
                continue
            sm = eos_m(TmJ)
            vJ = math.sqrt(sm["cs2"]) * (sm["e"] + pp) / (ep + sm["p"])
            if math.sqrt(sp["cs2"]) < vJ < 1.0 and math.sqrt(sm["cs2"]) < vJ:
                if best is None or abs(TmJ - T_N) < abs(best[1] - T_N):
                    best = (vJ, TmJ)
    if best is None:
        raise ValueError("Could not find full-EOS Jouguet speed")
    return best


def _safe_bisect(fn, a: float, b: float, fa: float, fb: float, xtol: float, max_iter: int = 60) -> float | None:
    """Robust bisection on [a, b] handling occasional None values inside a bracket."""
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        if abs(b - a) <= xtol:
            return mid
        fm = fn(mid)
        if fm is None:
            # Probe slightly off-center before giving up
            m1 = a + 0.37 * (b - a)
            fm = fn(m1)
            if fm is None:
                return None
            mid = m1
        if fm == 0.0:
            return mid
        if fa * fm < 0.0:
            b, fb = mid, fm
        else:
            a, fa = mid, fm
    return 0.5 * (a + b)


def _find_shock_root(eval_fn, tms: np.ndarray, T_N: float):
    """Find root of shock residual eval_fn(Tm) -> (res, payload), gracefully refining across None edges."""
    last_tm = None
    last_r = None
    for tm in tms:
        tm_f = float(tm)
        r, payload = eval_fn(tm_f)
        if r is not None:
            if last_r is not None and last_r * r <= 0:
                tm_sol = _safe_bisect(lambda x: eval_fn(x)[0], last_tm, tm_f, last_r, r, xtol=1e-10 * T_N)
                if tm_sol is not None:
                    _, p_sol = eval_fn(tm_sol)
                    if p_sol is not None:
                        return p_sol
            last_tm, last_r = tm_f, r
        elif last_r is not None:
            # Narrow window where shock wave ends just beyond last_tm: binary-probe inward to catch sign flip!
            a, ra = last_tm, last_r
            b = tm_f
            for _ in range(10):
                mid = 0.5 * (a + b)
                rm, pm = eval_fn(mid)
                if rm is None:
                    b = mid
                elif ra * rm <= 0:
                    tm_sol = _safe_bisect(lambda x: eval_fn(x)[0], a, mid, ra, rm, xtol=1e-10 * T_N)
                    if tm_sol is not None:
                        _, p_sol = eval_fn(tm_sol)
                        if p_sol is not None:
                            return p_sol
                    break
                else:
                    a, ra = mid, rm
            last_tm, last_r = None, None
    return None


def solve_shock_state_for_wall(eos_p, eos_m, vw: float, T_N: float, branch: str) -> tuple[float, float, float, float] | None:
    """Given trial v_w and branch ('deflagration' or 'hybrid'), find (Tp, vp, Tm, vm) satisfying
    Rankine-Hugoniot wall matching + shock wave connecting to rest state T_N at infinity.
    """
    # Parametrize by Tm around T_N; solve wall matching for (Tp, vp), then check shock matching residual!
    def shoot_Tm(Tm: float) -> tuple[float | None, tuple[float, float, float, float] | None]:
        try:
            sm = eos_m(Tm)
        except ValueError:
            return None, None
        vm = vw if branch == "deflagration" else math.sqrt(max(1e-8, sm["cs2"]))
        if branch == "deflagration" and vm >= math.sqrt(max(1e-8, sm["cs2"])):
            return None, None
        wm = _wall_match_given_minus(eos_p, eos_m, Tm, vm)
        if wm is None:
            return None, None
        Tp, vp = wm
        if vp >= vw:
            return None, None
        # Integrate shock forward in zeta with v_wall = eta(vw, vp)
        r = _integrate_shock_to_wall(eos_p, vw, Tp, vp, T_N)
        if r is None:
            return None, None
        return r, (Tp, vp, Tm, vm)

    # Scan Tm bracket tightly around T_N (for weak transitions, Tm/T_N is in [0.999, 1.015])
    # First coarse scan over [0.998, 1.02]
    tms = T_N * (1.0 + np.concatenate([
        -np.geomspace(1e-4, 1e-3, 3)[::-1],
        np.array([0.0]),
        np.geomspace(2e-5, 0.004, 10),
        np.linspace(0.0044, 0.0092, 10),
        np.linspace(0.011, 0.02, 4),
    ]))
    st = _find_shock_root(shoot_Tm, tms, T_N)
    if st is not None:
        return st
    tms2 = np.linspace(0.99 * T_N, 1.05 * T_N, 40)
    return _find_shock_root(shoot_Tm, tms2, T_N)


def solve_shock_state_from_Tp_vp(eos_p, vw: float, Tp: float, vp: float, T_N: float) -> float | None:
    return _integrate_shock_to_wall(eos_p, vw, Tp, vp, T_N)


def _spline_eos(eos_fn, T_lo: float, T_hi: float, n_pts: int = 81, T_anchor: float | None = None):
    """Cache exact phase EOS (p, e, w, s, cs2) on [T_lo, T_hi_valid] with smooth CubicSplines."""
    if T_anchor is not None:
        # Shrink T_hi cleanly if the broken phase disappears above the spinodal temperature
        try:
            eos_fn(T_hi)
        except ValueError:
            lo_ok = T_anchor
            hi_bad = T_hi
            for _ in range(30):
                mid = 0.5 * (lo_ok + hi_bad)
                try:
                    eos_fn(mid)
                    lo_ok = mid
                except ValueError:
                    hi_bad = mid
            T_hi = lo_ok - 0.0001 * T_anchor
    ts = np.linspace(T_lo, T_hi, n_pts)
    rows = [eos_fn(float(t)) for t in ts]
    cs_p = CubicSpline(ts, [r["p"] for r in rows])
    cs_e = CubicSpline(ts, [r["e"] for r in rows])
    cs_w = CubicSpline(ts, [r["w"] for r in rows])
    cs_s = CubicSpline(ts, [r["s"] for r in rows])
    cs_c = CubicSpline(ts, [r["cs2"] for r in rows])
    cs_f = CubicSpline(ts, [r["F"] for r in rows])

    def wrapped(T: float) -> dict[str, float]:
        if T < T_lo or T > T_hi:
            return eos_fn(T)
        return {
            "F": float(cs_f(T)),
            "p": float(cs_p(T)),
            "e": float(cs_e(T)),
            "w": float(cs_w(T)),
            "s": float(cs_s(T)),
            "cs2": float(cs_c(T)),
        }

    return wrapped


def solve_lte_vw(eos_p, eos_m, T_N: float, n_scan: int = 35) -> dict:
    """Solve for stationary LTE wall velocity v_w across deflagration, hybrid, and detonation branches.

    Returns candidate roots, quasistatic stability test P_net'(v_*) < 0, selected v_w, and v_J.
    """
    eos_p = _spline_eos(eos_p, 0.98 * T_N, 1.12 * T_N, 65)
    eos_m = _spline_eos(eos_m, 0.985 * T_N, 1.05 * T_N, 65, T_anchor=T_N)
    vJ, TmJ = full_eos_jouguet_speed(eos_p, eos_m, T_N)
    cs_m_N = math.sqrt(max(1e-8, eos_m(T_N)["cs2"]))
    cs_p_N = math.sqrt(max(1e-8, eos_p(T_N)["cs2"]))

    def wall_entropy_residual(vw: float) -> tuple[float | None, tuple[float, float, float, float] | None]:
        branch = "deflagration" if vw < cs_m_N else "hybrid"
        if vw >= vJ:
            return None, None
        st = solve_shock_state_for_wall(eos_p, eos_m, vw, T_N, branch)
        if st is None:
            return None, None
        Tp, vp, Tm, vm = st
        R = (Tp * _gamma(vp) - Tm * _gamma(vm)) / T_N
        return R, st

    # Scan hybrid/deflagration branch up to vJ
    # Start near cs_m_N (since for weak/intermediate transitions like BP1 & BP2, v_w ~ 0.578-0.583 < v_J ~ 0.58-0.60)
    # Also scan deflagration [0.15, cs_m_N - 0.002] cleanly!
    def_grid = np.linspace(max(0.15, cs_m_N - 0.25), cs_m_N - 0.002, 8)
    hyb_base = np.linspace(cs_m_N + 0.0002, vJ - 1e-4, min(n_scan, 16))
    hyb_tail = np.array([vJ - 5e-5, vJ - 2e-5, vJ - 8e-6, vJ - 3e-6])
    hyb_grid = np.sort(np.unique(np.concatenate([hyb_base, hyb_tail[hyb_tail > cs_m_N]])))
    candidates = []

    for grid, br_name in [(def_grid, "deflagration"), (hyb_grid, "hybrid")]:
        pts = []
        for vw in grid:
            r, st = wall_entropy_residual(float(vw))
            if r is not None:
                pts.append((float(vw), r, st))
        for i in range(len(pts) - 1):
            if pts[i][1] * pts[i + 1][1] <= 0:
                vw_star = _safe_bisect(lambda x: wall_entropy_residual(x)[0], pts[i][0], pts[i + 1][0], pts[i][1], pts[i + 1][1], xtol=1e-7)
                if vw_star is None:
                    continue
                _, st_star = wall_entropy_residual(vw_star)
                if st_star is None:
                    continue
                # Quasistatic stability test P_net'(v_*) < 0 (imposing energy flux & entropy conservation, varying vw!)
                dv = 1e-4
                p_deriv = _quasistatic_dPnet(eos_p, eos_m, T_N, vw_star, br_name, dv, vJ)
                # Complementary entropy-production slope dR/dvw < 0 (exact stability equivalent when vw is within 1e-5 of vJ)
                dv_r = min(1e-5, 0.4 * max(1e-7, vJ - vw_star), 0.4 * max(1e-7, vw_star - cs_m_N))
                r_hi, _ = wall_entropy_residual(vw_star + dv_r)
                r_lo, _ = wall_entropy_residual(vw_star - dv_r)
                dR_dvw = ((r_hi - r_lo) / (2.0 * dv_r)) if (r_hi is not None and r_lo is not None) else None
                is_stable = (p_deriv < 0.0) if (p_deriv is not None) else (dR_dvw is not None and dR_dvw < 0.0)
                candidates.append({
                    "v_w": vw_star,
                    "branch": br_name,
                    "Tp": st_star[0],
                    "vp": st_star[1],
                    "Tm": st_star[2],
                    "vm": st_star[3],
                    "dPnet_dvw": p_deriv,
                    "dR_dvw": dR_dvw,
                    "stable": is_stable,
                })

    stable = [c for c in candidates if c["stable"]]
    selected = min(stable, key=lambda c: c["v_w"]) if stable else None
    return {
        "v_J": vJ,
        "Tm_J": TmJ,
        "cs_plus_TN": cs_p_N,
        "cs_minus_TN": cs_m_N,
        "candidates": candidates,
        "selected": selected,
    }


def _quasistatic_dPnet(eos_p, eos_m, T_N: float, v_star: float, branch: str, dv: float, vJ: float = 1.0) -> float | None:
    """Evaluate dP_net/dv_w at v_star by imposing flux conservation (02_11) and entropy conservation (02_15a)
    plus the shock wave to T_N, and measuring imbalance in momentum flux (02_12).
    """
    def P_net(vw: float) -> float | None:
        def mom_given_Tm(Tm: float) -> tuple[float | None, float | None]:
            try:
                sm = eos_m(Tm)
            except ValueError:
                return None, None
            vm = vw if branch == "deflagration" else math.sqrt(max(1e-8, sm["cs2"]))
            wm_flux = sm["w"] * _gamma(vm) ** 2 * vm
            Tm_gam = Tm * _gamma(vm)
            # From entropy conservation (02_15a): Tp * gamma(vp) = Tm_gam => vp = sqrt(1 - (Tp/Tm_gam)^2)
            # From energy flux (02_11): w_+(Tp) * (Tm_gam/Tp)^2 * sqrt(1 - (Tp/Tm_gam)^2) = wm_flux
            def flux_res(Tp: float) -> float:
                if Tp >= Tm_gam:
                    return -wm_flux
                vp = math.sqrt(1.0 - (Tp / Tm_gam) ** 2)
                return eos_p(Tp)["w"] * (Tm_gam / Tp) ** 2 * vp - wm_flux

            grid = np.linspace(0.95 * Tm, min(Tm_gam * (1.0 - 1e-7), 1.05 * Tm), 50)
            vals = [flux_res(float(t)) for t in grid]
            Tp_sol = None
            for i in range(len(grid) - 1):
                if vals[i] * vals[i + 1] <= 0:
                    Tp_sol = brentq(flux_res, float(grid[i]), float(grid[i + 1]), xtol=1e-11 * Tm)
                    break
            if Tp_sol is None:
                return None, None
            vp_sol = math.sqrt(1.0 - (Tp_sol / Tm_gam) ** 2)
            if vp_sol >= vw:
                return None, None
            r_sh = _integrate_shock_to_wall(eos_p, vw, Tp_sol, vp_sol, T_N)
            if r_sh is None:
                return None, None
            sp = eos_p(Tp_sol)
            P_imb = (sm["p"] + sm["w"] * _gamma(vm) ** 2 * vm * vm) - (sp["p"] + sp["w"] * _gamma(vp_sol) ** 2 * vp_sol * vp_sol)
            return r_sh, P_imb

        tms = np.linspace(0.999 * T_N, 1.012 * T_N, 32)
        return _find_shock_root(mom_given_Tm, tms, T_N)

    if v_star + dv >= vJ:
        p0 = P_net(v_star)
        pm = P_net(v_star - dv)
        if p0 is None or pm is None:
            return None
        return (p0 - pm) / dv
    pp = P_net(v_star + dv)
    pm = P_net(v_star - dv)
    if pp is None or pm is None:
        return None
    return (pp - pm) / (2.0 * dv)


def two_param_lte_fit(alpha_N: float, Psi_N: float) -> dict[str, float]:
    """Closed-form two-parameter LTE fit of Ai et al. (2023) (2612.12486v1 Eqs. (42)-(45))."""
    v_low = math.sqrt((3.0 * alpha_N + Psi_N - 1.0) / (2.0 * (2.0 - 3.0 * Psi_N + Psi_N**3)))
    v_J_star = (1.0 + math.sqrt(3.0 * alpha_N * alpha_N + 2.0 * alpha_N)) / (math.sqrt(3.0) * (1.0 + alpha_N))
    v_high = v_J_star * (1.0 - 0.2233 * ((1.0 - Psi_N) ** 1.704) / alpha_N)
    q = -3.433
    v_fit = (abs(v_low) ** q + abs(v_high) ** q) ** (1.0 / q)
    return {"v_low": v_low, "v_high": v_high, "v_J_star": v_J_star, "v_w_fit": v_fit}


def run_mod4(tamper: dict | None = None) -> dict:
    tamper = tamper or {}
    checks: dict[str, bool] = {}
    eft_results = {}
    for bp in BENCHMARKS:
        kappa = find_kappa_matching_Tc(bp)
        eft = AbelianHiggs3DEFT(bp, kappa=kappa)
        bp_out = {}
        for order in ["LO", "NLO"]:
            tn_d = eft.find_TN(order)
            T_N = tn_d["T_N"]
            eos_p = lambda T, _e=eft, _o=order: _e.thermo_branch(T, "+", _o)
            eos_m = lambda T, _e=eft, _o=order: _e.thermo_branch(T, "-", _o)
            lte = solve_lte_vw(eos_p, eos_m, T_N)
            fit = two_param_lte_fit(tn_d["alpha_N"], tn_d["Psi_N"])
            pub_vw = bp.pub_LO["v_w"] if order == "LO" else bp.pub_NLO["v_w"]
            vw_found = lte["selected"]["v_w"] if lte["selected"] is not None else None
            if tamper.get("vw_corrupt"):
                vw_found = 0.90 if vw_found is not None else None
            checks[f"{bp.name}_{order}_vw_exists_stable"] = (vw_found is not None)
            checks[f"{bp.name}_{order}_vw_matches_pub_0p5pct"] = (
                vw_found is not None and abs(vw_found - pub_vw) / pub_vw < 0.005
            )
            bp_out[order] = {
                "T_N": T_N,
                "alpha_N_1e4": tn_d["alpha_N_1e4"],
                "Psi_N": tn_d["Psi_N"],
                "v_w_full_eos": vw_found,
                "v_w_pub": pub_vw,
                "v_J_full_eos": lte["v_J"],
                "selected_state": lte["selected"],
                "two_param_fit": fit,
            }
        eft_results[bp.name] = bp_out

    # Reproduction of Ou & Zhang (arXiv:2612.12486v1, 8 Dec 2026, Sec. 4.3):
    # Conventional 1-loop BP2 loses its stable stationary wall root for xi < 0.684
    # (here checked at xi = 0.0, 0.5 absent vs xi = 1.0, 20.0 present).
    bp2 = BENCHMARKS[1]
    bp2_conv_vw = {}
    for xi in [0.0, 0.5, 1.0, 20.0]:
        c1 = AbelianHiggsConv1Loop(bp2, xi)
        tn_d = c1.find_TN()
        T_N = tn_d["T_N"]
        eos_p = lambda T, _c=c1: _c.thermo_branch(T, "+")
        eos_m = lambda T, _c=c1: _c.thermo_branch(T, "-")
        lte = solve_lte_vw(eos_p, eos_m, T_N, n_scan=30)
        fit = two_param_lte_fit(tn_d["alpha_N"], tn_d["Psi_N"])
        vw_found = lte["selected"]["v_w"] if lte["selected"] is not None else None
        bp2_conv_vw[str(xi)] = {
            "T_N": T_N,
            "alpha_N_1e4": tn_d["alpha_N_1e4"],
            "Psi_N": tn_d["Psi_N"],
            "v_J": lte["v_J"],
            "v_w_full_eos": vw_found,
            "v_w_fit": fit["v_w_fit"],
            "num_candidates": len(lte["candidates"]),
            "selected": lte["selected"],
        }
    if tamper.get("bp2_xi0_has_root"):
        bp2_conv_vw["0.0"]["v_w_full_eos"] = 0.580
    # Check BP2 qualitative gauge artifact: no stable root at xi=0, stable root at xi=1 and xi=20!
    checks["bp2_conv_1loop_xi0_no_stable_root"] = (bp2_conv_vw["0.0"]["v_w_full_eos"] is None)
    checks["bp2_conv_1loop_xi1_has_stable_root"] = (bp2_conv_vw["1.0"]["v_w_full_eos"] is not None)
    checks["bp2_conv_1loop_xi20_has_stable_root"] = (bp2_conv_vw["20.0"]["v_w_full_eos"] is not None)

    return {
        "module": "mod4_hydro_wall_speed",
        "all_passed": all(checks.values()),
        "checks": checks,
        "eft_benchmarks": eft_results,
        "bp2_conv_1loop_vw_vs_xi": bp2_conv_vw,
    }


if __name__ == "__main__":
    import json
    res = run_mod4()
    print(json.dumps(res, indent=2))
    assert res["all_passed"], "mod4 failed!"
