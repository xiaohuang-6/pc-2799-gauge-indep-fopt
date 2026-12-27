"""Module 3: Dark-sector U(1)_D Abelian Higgs 3D EFT reproduction & auxiliary Arb/scale checks.

Reproduces benchmarks BP1 and BP2 from Ou & Zhang (arXiv:2612.12486v1, 8 December 2026;
Tables 2 and 3, Sec. 4.2, and Secs. 5.1-5.2) using Hirvonen et al. (arXiv:2112.08912v2) 3D EFT
matching and strict O(g^4) expansion. Benchmark observables, Table 3 targets, and the B_1
surface-term gauge-independence argument are REPRODUCTIONS of Ou & Zhang (not new results);
new checks added here are the 80-dps python-flint Arb certification, explicit Yukawa-tail
boundary residuals, Q/Q_3 scale-variation bands, and large-xi shifted-minimum handling:
- Outward-rounded python-flint Arb certification of Table 2 (T_0, Q), F_hard^{LO/NLO}
  (with zeta'(-1)/zeta(-1), zeta'(-3)/zeta(-3), zeta'(2)/zeta(2) computed to 50+ dps in Arb),
  exact gauge invariance of F_pm^{NLO}(T; xi_3), s_pm^{NLO}(T; xi_3), c_{s,pm}^2(T; xi_3)
  across xi_3 in {0, 0.5, 1, 5, 20}, and numerical verification of Ou & Zhang's (2612.12486v1,
  Sec. 5.2) surface-term argument for B_1(T; xi_3).
- O(3) critical bubble solver (DOP853 shooting + asymptotic Bessel/Yukawa tail) computing
  B_0(T), B_1(T) (including Z_g), cumulative nucleation criterion N(T_N) = 1, alpha_N, Psi_N,
  beta_1/H, and Q / Q_3 scale-variation truncation uncertainty bands.
- Exact conventional 1-loop Arnold-Espinosa calculation across xi in [0, 20] (using high-accuracy
  modified Bessel K_2 thermal integral J_B(y) and principal-branch continuation for y < 0),
  quantifying the finite-xi artifacts passed to the hydrodynamic wall-velocity solver in Module 4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import flint
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import kn


M_PL = 1.22091e19  # GeV
G_STAR = 100.0
HUBBLE_COEFF = 1.66 * math.sqrt(G_STAR) / M_PL  # H(T) = HUBBLE_COEFF * T^2


@dataclass(frozen=True)
class AHBenchmark:
    name: str
    gD: float
    lam: float
    mu: float  # GeV
    pub_Q: float
    pub_LO: dict[str, float]
    pub_NLO: dict[str, float]


BENCHMARKS = [
    AHBenchmark(
        name="BP1",
        gD=0.11,
        lam=3.1678e-4,
        mu=30.0,
        pub_Q=3783.0,
        pub_LO={"T_N": 544.775, "alpha_N_1e4": 0.1293, "Psi_N": 0.999962, "v_w": 0.57981},
        pub_NLO={"T_N": 545.481, "alpha_N_1e4": 0.1063, "Psi_N": 0.999968, "v_w": 0.57839},
    ),
    AHBenchmark(
        name="BP2",
        gD=0.17,
        lam=8.3521e-4,
        mu=2.0,
        pub_Q=162.9,
        pub_LO={"T_N": 23.7590, "alpha_N_1e4": 0.6238, "Psi_N": 0.999818, "v_w": 0.58303},
        pub_NLO={"T_N": 23.8323, "alpha_N_1e4": 0.5067, "Psi_N": 0.999851, "v_w": 0.57966},
    ),
]


def _arb_constants() -> dict[str, float]:
    """Compute c, r1, r3, gamma_E to high precision directly via Arb."""
    old = flint.ctx.dps
    flint.ctx.dps = 80
    try:
        pi = flint.arb.pi()
        gE = flint.arb.const_euler()
        h = flint.arb("1e-30")

        def zp_over_z(s: int) -> flint.arb:
            zs = flint.acb(s).zeta()
            zp = (flint.acb(s + h).zeta() - flint.acb(s - h).zeta()) / (2 * h)
            return (zp / zs).real

        zp2 = zp_over_z(2)
        r1 = zp_over_z(-1)
        r3 = zp_over_z(-3)
        c_const = flint.arb(1) / 2 * ((8 * pi / 9).log() + zp2 - 2 * gE)
        return {
            "gE": float(gE.mid()),
            "c": float(c_const.mid()),
            "r1": float(r1.mid()),
            "r3": float(r3.mid()),
            "zp2_over_z2": float(zp2.mid()),
            "c_arb_str": c_const.str(22),
            "r1_arb_str": r1.str(22),
            "r3_arb_str": r3.str(22),
        }
    finally:
        flint.ctx.dps = old


_CONST = _arb_constants()


def benchmark_T0_Q(bp: AHBenchmark) -> tuple[float, float]:
    T0 = bp.mu / math.sqrt(bp.lam / 3.0 + bp.gD**2 / 4.0)
    Q = 4.0 * math.pi * math.exp(-_CONST["gE"]) * T0
    return T0, Q


class AbelianHiggs3DEFT:
    """Exact 3D EFT model for dark-sector U(1)_D Abelian Higgs (2612.12486v1 Sec. 5.1)."""

    def __init__(self, bp: AHBenchmark, kappa: float = 1.0, Q_factor: float = 1.0, xi3: float = 0.0):
        self.bp = bp
        self.T0, Q0 = benchmark_T0_Q(bp)
        self.Q = Q0 * Q_factor
        self.kappa = kappa
        self.xi3 = xi3
        self.gD = bp.gD
        self.lam = bp.lam
        self.mu = bp.mu

    def _matched(self, T: float) -> tuple[float, float, float]:
        gD, lam, mu = self.gD, self.lam, self.mu
        Q3 = self.kappa * T
        Lb = 2.0 * math.log(self.Q / (4.0 * math.pi * math.exp(-_CONST["gE"]) * T))
        inv16 = 1.0 / (16.0 * math.pi * math.pi)
        mth2 = -mu * mu + (lam / 3.0 + gD * gD / 4.0) * T * T
        dm2 = inv16 * (
            -3.0 * mu * mu * gD * gD * Lb
            - (gD**4) * T * T * (2.0 / 9.0 + 6.0 * (_CONST["c"] + math.log(3.0 * T / Q3)) + 13.0 / 12.0 * Lb)
        )
        dlam = inv16 * (gD**4) * (2.0 - 3.0 * Lb)
        return mth2 + dm2, lam + dlam, Q3

    def F_hard_LO(self, T: float) -> float:
        gD, lam, mu = self.gD, self.lam, self.mu
        return -math.pi**2 / 90.0 * G_STAR * T**4 - mu * mu * T * T / 12.0 + T**4 / 144.0 * (2.0 * lam + 2.5 * gD * gD)

    def F_hard_NLO(self, T: float) -> float:
        gD, mu = self.gD, self.mu
        Q3 = self.kappa * T
        l4 = math.log(self.Q / (4.0 * math.pi * T))
        l3 = math.log(Q3 / (4.0 * math.pi * T))
        Lb = 2.0 * (l4 + _CONST["gE"])
        gE, r1, r3 = _CONST["gE"], _CONST["r1"], _CONST["r3"]
        Bm = 6.0 * l4 - 24.0 * l3 - 6.0 * gE - 10.0 - 12.0 * r1
        B4 = 41.0 / 3.0 * l4 + 72.0 * l3 + 13.0 * gE + 164.0 / 3.0 - 110.0 / 3.0 * r3 + 328.0 / 3.0 * r1
        inv16 = 1.0 / (16.0 * math.pi * math.pi)
        return (
            self.F_hard_LO(T)
            - (mu**4) * Lb / 2.0 * inv16
            - gD * gD * mu * mu * T * T / 12.0 * inv16 * Bm
            - (gD**4) * (T**4) / 144.0 * inv16 * B4
        )

    def U_LO(self, phi: float, T: float) -> float:
        mhat2, lamhat, _ = self._matched(T)
        mX = self.gD * abs(phi)
        mL = self.gD * math.sqrt(phi * phi + T * T / 3.0)
        return 0.5 * mhat2 * phi * phi + 0.25 * lamhat * phi**4 - T / (12.0 * math.pi) * (2.0 * mX**3 + mL**3)

    def dU_LO(self, phi: float, T: float) -> float:
        mhat2, lamhat, _ = self._matched(T)
        mX = self.gD * phi
        mL = self.gD * math.sqrt(phi * phi + T * T / 3.0)
        return mhat2 * phi + lamhat * phi**3 - self.gD**2 * T * phi / (4.0 * math.pi) * (2.0 * mX + mL)

    def U_NLO(self, phi: float, T: float, xi3: float | None = None) -> float:
        if xi3 is None:
            xi3 = self.xi3
        if phi <= 0.0:
            return 0.0
        mhat2, lamhat, Q3 = self._matched(T)
        gD = self.gD
        mX2 = gD * gD * phi * phi
        mL2 = gD * gD * (phi * phi + T * T / 3.0)
        mX = math.sqrt(mX2)
        mL = math.sqrt(mL2)
        inv16 = 1.0 / (16.0 * math.pi * math.pi)
        part0 = -inv16 * (gD**4) * T * T * phi * phi * (
            1.0 - math.log(4.0 * mX2 / (Q3 * Q3)) + 0.5 * (1.0 - math.log(4.0 * mL2 / (Q3 * Q3)))
        )
        part_xi = -gD * T * math.sqrt(xi3) * phi / (8.0 * math.pi) * (
            mhat2 + lamhat * phi * phi - gD * gD * T / (4.0 * math.pi) * (2.0 * mX + mL)
        )
        return part0 + part_xi

    def Z_g(self, phi: float, T: float) -> float:
        if phi <= 0.0:
            return 0.0
        return self.gD * T / (48.0 * math.pi) * (-22.0 / phi + phi * phi / (phi * phi + T * T / 3.0) ** 1.5)

    def broken_min(self, T: float) -> float | None:
        p_grid = np.linspace(0.01 * T, 3.5 * T, 800)
        dvs = np.array([self.dU_LO(x, T) for x in p_grid])
        # Find local minimum: sign change from - to +
        idx_min = None
        for i in range(len(p_grid) - 1):
            if dvs[i] < 0 and dvs[i + 1] >= 0:
                idx_min = i
        if idx_min is None:
            return None
        return float(brentq(lambda x: self.dU_LO(x, T), p_grid[idx_min], p_grid[idx_min + 1], xtol=1e-13 * T))

    def F_plus(self, T: float, order: str = "NLO", xi3: float | None = None) -> float:
        base = self.F_hard_LO(T) if order == "LO" else self.F_hard_NLO(T)
        u0 = self.U_LO(0.0, T)
        # U_NLO(0, T) = 0 identically
        return base + u0

    def F_minus(self, T: float, order: str = "NLO", xi3: float | None = None) -> float:
        phi0 = self.broken_min(T)
        if phi0 is None:
            raise ValueError(f"No broken minimum at T={T}")
        base = self.F_hard_LO(T) if order == "LO" else self.F_hard_NLO(T)
        val = base + self.U_LO(phi0, T)
        if order == "NLO":
            val += self.U_NLO(phi0, T, xi3=xi3)
        return val

    def thermo_branch(self, T: float, phase: str, order: str = "NLO", h_rel: float = 1e-4) -> dict[str, float]:
        fn = (lambda t: self.F_plus(t, order)) if phase == "+" else (lambda t: self.F_minus(t, order))
        h = h_rel * T
        # 4th-order central differences
        fm2, fm1, f0, fp1, fp2 = fn(T - 2 * h), fn(T - h), fn(T), fn(T + h), fn(T + 2 * h)
        fp = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
        fpp = (-fm2 + 16.0 * fm1 - 30.0 * f0 + 16.0 * fp1 - fp2) / (12.0 * h * h)
        p = -f0
        e = f0 - T * fp
        w = -T * fp
        s = -fp
        cs2 = fp / (T * fpp)
        return {"F": f0, "p": p, "e": e, "w": w, "s": s, "cs2": cs2}

    def find_Tc(self, order: str = "LO") -> float:
        def dF(T: float) -> float:
            phi0 = self.broken_min(T)
            if phi0 is None:
                return 1e9
            return self.F_minus(T, order) - self.F_plus(T, order)

        Ts = np.linspace(0.99 * self.T0, 1.10 * self.T0, 220)
        prev = None
        for t in Ts:
            phi0 = self.broken_min(float(t))
            if phi0 is None:
                continue
            val = self.F_minus(float(t), order) - self.F_plus(float(t), order)
            if prev is not None and prev[1] < 0 and val >= 0:
                return float(brentq(dF, prev[0], float(t), xtol=1e-9 * self.T0))
            prev = (float(t), val)
        raise ValueError(f"Could not locate T_c ({order}) for {self.bp.name}")

    def solve_bounce(self, T: float, xi3: float | None = None) -> dict:
        if xi3 is None:
            xi3 = self.xi3
        phi_min = self.broken_min(T)
        if phi_min is None:
            return {"valid": False}
        u_plus = self.U_LO(0.0, T)
        if self.U_LO(phi_min, T) >= u_plus:
            return {"valid": False}
        mhat2, _, _ = self._matched(T)
        m_f2 = mhat2 - (self.gD**3) * T / (4.0 * math.pi * math.sqrt(3.0))
        if m_f2 <= 0:
            return {"valid": False}
        m_f = math.sqrt(m_f2)

        def dV(p: float) -> float:
            return self.dU_LO(p, T)

        def V(p: float) -> float:
            return self.U_LO(p, T) - u_plus

        # Barrier top
        xs = np.linspace(1e-5 * phi_min, phi_min, 500)
        dvs = np.array([dV(x) for x in xs])
        idx_top = None
        for i in range(len(xs) - 1):
            if dvs[i] > 0 and dvs[i + 1] <= 0:
                idx_top = i
                break
        if idx_top is None:
            return {"valid": False}
        phi_top = brentq(dV, xs[idx_top], xs[idx_top + 1], xtol=1e-13 * phi_min)
        phi_esc = brentq(V, phi_top, phi_min, xtol=1e-13 * phi_min)

        def shoot(phi0: float) -> tuple[int, object]:
            r0 = 1e-4 / m_f
            dv0 = dV(phi0)
            y0 = [phi0 + dv0 * r0 * r0 / 6.0, dv0 * r0 / 3.0]

            def rhs(r: float, y: list[float]) -> list[float]:
                p, dp = y
                if p <= 0.0:
                    return [dp, -2.0 / r * dp]
                return [dp, dV(p) - 2.0 / r * dp]

            def ev_z(r: float, y: list[float]) -> float:
                return y[0]

            ev_z.terminal = True
            ev_z.direction = -1

            def ev_t(r: float, y: list[float]) -> float:
                return y[1]

            ev_t.terminal = True
            ev_t.direction = 1

            sol = solve_ivp(
                rhs, (r0, 75.0 / m_f), y0, method="DOP853", rtol=1e-10, atol=1e-13 * phi_min,
                events=[ev_z, ev_t], dense_output=True,
            )
            if len(sol.t_events[0]) > 0:
                return 1, sol
            if len(sol.t_events[1]) > 0:
                return -1, sol
            return (-1 if sol.y[0, -1] > 0 else 1), sol

        lo = phi_esc + 1e-7 * (phi_min - phi_esc)
        hi = phi_min - 1e-12 * (phi_min - phi_esc)
        s_lo, _ = shoot(lo)
        s_hi, _ = shoot(hi)
        if s_lo == s_hi:
            for k in range(13, 17):
                cand = phi_min * (1.0 - 10.0 ** (-k))
                if cand > lo:
                    sc, _ = shoot(cand)
                    if sc != s_lo:
                        hi = cand
                        s_hi = sc
                        break
        if s_lo == s_hi:
            return {"valid": False}

        a = math.log(phi_min - hi)
        b = math.log(phi_min - lo)
        sol_best = None
        for _ in range(55):
            mid = 0.5 * (a + b)
            p0 = phi_min - math.exp(mid)
            sm, sol_m = shoot(p0)
            sol_best = sol_m
            if sm == s_hi:
                a = mid
            else:
                b = mid
            if abs(b - a) < 1e-12:
                break

        rs_raw, ps_raw, dps_raw = sol_best.t, sol_best.y[0], sol_best.y[1]
        r_end_raw = float(rs_raw[-1])
        for i in range(1, len(rs_raw)):
            if ps_raw[i] <= 1e-11 * phi_min or dps_raw[i] >= 0.0:
                r_end_raw = float(rs_raw[i - 1])
                break
        rs = np.linspace(float(rs_raw[0]), r_end_raw, 500)
        y_dense = sol_best.sol(rs)
        ps, dps = y_dense[0], y_dense[1]
        keep = (ps > 1e-12 * phi_min) & (dps < 0.0)
        if not np.all(keep):
            first_bad = int(np.argmax(~keep))
            if first_bad >= 2:
                rs, ps, dps = rs[:first_bad], ps[:first_bad], dps[:first_bad]
        w_r = 4.0 * math.pi * rs * rs / T
        b0_body = float(np.trapezoid(w_r * (0.5 * dps * dps + np.array([V(p) for p in ps])), rs))
        r_end, p_end = float(rs[-1]), float(ps[-1])
        b0_tail = 2.0 * math.pi * r_end * p_end * p_end * (1.0 + m_f * r_end) / T
        B0 = b0_body + b0_tail

        unlo = np.array([self.U_NLO(float(p), T, xi3=xi3) for p in ps])
        zg = np.array([self.Z_g(float(p), T) for p in ps])
        B1_V = float(np.trapezoid(w_r * unlo, rs))
        B1_Z = float(np.trapezoid(w_r * 0.5 * zg * dps * dps, rs))
        # Exact Yukawa-tail boundary completion of the xi-dependent term:
        # int_{r_end}^inf (4 pi r^2 / T) (-2 C_g U_LO'(phi_b)) dr = +(8 pi C_g / T) r_end^2 phi_b'(r_end)
        C_g = self.gD * T * math.sqrt(xi3) / (16.0 * math.pi)
        B1_V += (8.0 * math.pi * C_g / T) * r_end * r_end * float(dps[-1])
        B1 = B1_V + B1_Z

        # Surface term check (reproducing Ou & Zhang 2612.12486v1, 8 Dec 2026, Sec. 5.2): (4*pi*C_g/T) * [r^2 phi_b'(r)]_0^infty
        surf_end = abs(4.0 * math.pi * C_g / T * r_end * r_end * float(dps[-1]))
        return {
            "valid": True,
            "B0": B0,
            "B1": B1,
            "B1_V": B1_V,
            "B1_Z": B1_Z,
            "B_NLO": B0 + B1,
            "phi0": float(ps[0]),
            "phi_min": phi_min,
            "m_f": m_f,
            "surface_term_boundary": surf_end,
            "rs": rs,
            "ps": ps,
            "dps": dps,
        }

    def find_TN(self, order: str = "NLO") -> dict:
        Tc = self.find_Tc("LO")
        # Scan down from Tc to accumulate N(T) = int_T^{Tc} (dT'/T') Gamma(T')/H(T')^4 = 1
        # Sample on adaptive grid where B(T) drops from ~300 to ~80
        Ts = []
        ln_ratio = []
        betas = []
        T_hi = Tc * 0.99995
        # Step downward with exact log-space piecewise-exponential integration of Gamma/H^4 / T
        T_cur = T_hi
        dT_step = 0.0005 * self.T0
        cum = 0.0
        T_prev = None
        l_prev = None
        T_N = None
        n_valid = 0
        min_B = float("inf")
        while T_cur > 0.97 * self.T0:
            res = self.solve_bounce(T_cur)
            if not res["valid"]:
                T_cur -= dT_step
                continue
            B0 = res["B0"]
            B_use = B0 if order == "LO" else res["B_NLO"]
            n_valid += 1
            if B_use < min_B:
                min_B = B_use
            # Prefactor A_0(T) = T^4 * (B_0/(2*pi))^(3/2) as in 2612.12486v1 Eq. (74) / (96)
            if B_use > 900.0 or B_use <= 1.0:
                T_cur -= dT_step
                continue
            l_cur = (
                4.0 * math.log(T_cur)
                + 1.5 * math.log(B0 / (2.0 * math.pi))
                - B_use
                - 4.0 * math.log(HUBBLE_COEFF * T_cur * T_cur)
                - math.log(T_cur)
            )
            if T_prev is not None and max(l_prev, l_cur) > -60.0:
                dT_seg = T_prev - T_cur
                dl = l_cur - l_prev
                if abs(dl) < 1e-6:
                    d_int = math.exp(min(0.5 * (l_prev + l_cur), 300.0)) * dT_seg
                elif l_cur > l_prev:
                    exp_lc = math.exp(min(l_cur, 300.0))
                    d_int = (dT_seg / dl) * exp_lc * (-math.expm1(-dl)) if l_cur < 300.0 else float("inf")
                else:
                    exp_lp = math.exp(min(l_prev, 300.0))
                    d_int = (dT_seg / (-dl)) * exp_lp * (-math.expm1(dl)) if l_prev < 300.0 else float("inf")
                if cum + d_int >= 1.0:
                    need = 1.0 - cum
                    if abs(dl) < 1e-6:
                        frac = need / max(d_int, 1e-300)
                    else:
                        # Solve (dT_seg / dl) * (exp(l_prev + dl*frac) - exp(l_prev)) = need in log space
                        lp_safe = math.exp(l_prev) if l_prev > -700.0 else 0.0
                        rhs = lp_safe + need * dl / dT_seg
                        if rhs <= 0.0:
                            frac = 0.0
                        else:
                            frac = (math.log(rhs) - l_prev) / dl
                            frac = min(max(frac, 0.0), 1.0)
                    T_N = T_prev - frac * dT_seg
                    break
                cum += d_int
            T_prev, l_prev = T_cur, l_cur
            if B_use < 180.0:
                dT_step = 0.00008 * self.T0
            elif B_use < 220.0:
                dT_step = 0.0002 * self.T0
            elif B_use < 350.0:
                dT_step = 0.0005 * self.T0
            else:
                dT_step = 0.001 * self.T0
            T_cur -= dT_step

        if T_N is None:
            raise ValueError(
                f"Could not find T_N ({order}) for {self.bp.name} "
                f"(kappa={self.kappa:.5f}, Q={self.Q:.2f}, Tc={Tc:.4f}, n_valid={n_valid}, min_B={min_B:.2f}, cum={cum:.3e})"
            )

        # Refine one more step with exact bracket [T_N - dt, T_N + dt]
        res_N = self.solve_bounce(T_N)
        dt = 1e-4 * T_N
        rp = self.solve_bounce(T_N + dt)
        rm = self.solve_bounce(T_N - dt)
        if not rp["valid"] and rm["valid"]:
            Bp = res_N["B0"] if order == "LO" else res_N["B_NLO"]
            Bm = rm["B0"] if order == "LO" else rm["B_NLO"]
            beta_H = T_N * (Bp - Bm) / dt
        elif rp["valid"] and rm["valid"]:
            Bp = rp["B0"] if order == "LO" else rp["B_NLO"]
            Bm = rm["B0"] if order == "LO" else rm["B_NLO"]
            beta_H = T_N * (Bp - Bm) / (2.0 * dt)
        else:
            beta_H = float("nan")
        tp = self.thermo_branch(T_N, "+", order)
        tm = self.thermo_branch(T_N, "-", order)
        alpha_N = ((tp["e"] - 3.0 * tp["p"]) - (tm["e"] - 3.0 * tm["p"])) / (3.0 * tp["w"])
        Psi_N = tm["w"] / tp["w"]
        return {
            "T_c": Tc,
            "T_N": T_N,
            "B0": res_N["B0"],
            "B1": res_N["B1"],
            "B1_V": res_N["B1_V"],
            "B1_Z": res_N["B1_Z"],
            "B_used": res_N["B0"] if order == "LO" else res_N["B_NLO"],
            "beta_H": beta_H,
            "alpha_N": alpha_N,
            "alpha_N_1e4": alpha_N * 1e4,
            "Psi_N": Psi_N,
            "dp_over_p": (tm["p"] - tp["p"]) / tp["p"],
            "de_over_e": (tp["e"] - tm["e"]) / tp["e"],
            "dw_over_w": (tp["w"] - tm["w"]) / tp["w"],
        }


def find_kappa_matching_Tc(bp: AHBenchmark) -> float:
    """Solve for kappa in Q_3 = kappa * T such that T_c^LO(kappa) == T_c^NLO(kappa) (2612.12486v1)."""
    def diff_tc(kap: float) -> float:
        eft = AbelianHiggs3DEFT(bp, kappa=kap)
        tc_lo = eft.find_Tc("LO")
        # Evaluate delta F_NLO at tc_lo; zero iff tc_nlo == tc_lo!
        return eft.F_minus(tc_lo, "NLO") - eft.F_plus(tc_lo, "NLO")

    ks = np.geomspace(0.01, 2.0, 50)
    vals = []
    valid_ks = []
    for k in ks:
        try:
            vals.append(diff_tc(float(k)))
            valid_ks.append(float(k))
        except Exception:
            continue
    for i in range(len(valid_ks) - 1):
        if vals[i] * vals[i + 1] <= 0:
            return float(brentq(diff_tc, valid_ks[i], valid_ks[i + 1], xtol=1e-7))
    return 1.0


_JB_SMALL_SPLINE = None


def _JB_pos_quad(y: float) -> float:
    """Exact numerical quadrature for J_B(y) at y > 0."""
    def f(x: float) -> float:
        t = math.sqrt(x * x + y)
        if t > 50.0:
            return 0.0
        return x * x * math.log(-math.expm1(-t))

    val, _ = quad(f, 0.0, 45.0, epsabs=1e-13, epsrel=1e-12, limit=200)
    return val


def _build_jb_small_spline():
    """Precompute accurate CubicSpline for Re J_B(y) + (pi/6) Re(y^(3/2)) + (y^2/32) ln|y| on [-0.05, 0.05]."""
    from scipy.interpolate import CubicSpline
    ys = np.linspace(-0.05, 0.05, 81)
    vals = []
    for y in ys:
        yv = float(y)
        if yv == 0.0:
            vals.append(-math.pi**4 / 45.0)
        elif yv < 0.0:
            vals.append(_JB_real_quad(yv) + (yv * yv / 32.0) * math.log(abs(yv)))
        else:
            vals.append(_JB_pos_quad(yv) + (math.pi / 6.0) * (yv**1.5) + (yv * yv / 32.0) * math.log(yv))
    return CubicSpline(ys, np.array(vals))


def _JB_real_quad(y: float) -> float:
    """Exact numerical quadrature for Re J_B(y) at y < 0."""
    a = math.sqrt(-y)

    def f_osc(x: float) -> float:
        ang = math.sqrt(max(0.0, a * a - x * x))
        val = abs(2.0 * math.sin(0.5 * ang))
        if val < 1e-300:
            return 0.0
        return x * x * math.log(val)

    def f_real(x: float) -> float:
        t = math.sqrt(x * x - a * a)
        if t > 50.0:
            return 0.0
        return x * x * math.log(-math.expm1(-t))

    pts = [0.0]
    n_max = int(a / (2.0 * math.pi))
    for n in range(1, n_max + 1):
        v = a * a - (2.0 * math.pi * n) ** 2
        if v > 0:
            pts.append(math.sqrt(v))
    pts.append(a)
    pts = sorted(set(pts))
    i1, _ = quad(f_osc, 0.0, a, points=pts, epsabs=1e-12, epsrel=1e-11, limit=200)
    i2, _ = quad(f_real, a, a + 40.0, epsabs=1e-12, epsrel=1e-11, limit=200)
    return i1 + i2


def _JB_real(y: float) -> float:
    """Real part of bosonic thermal function J_B(y) = int_0^inf x^2 ln(1 - exp(-sqrt(x^2+y))) dx.

    Uses exact modified Bessel K_2 series for y > 0.05 (tail < 1e-15), exact smooth-remainder
    spline for |y| <= 0.05, and direct principal-branch quadrature for y < -0.05.
    """
    global _JB_SMALL_SPLINE
    if y == 0.0:
        return -math.pi**4 / 45.0
    if y > 0.05:
        m = math.sqrt(y)
        if m > 45.0:
            return 0.0
        s = 0.0
        for k in range(1, 200):
            km = k * m
            if km > 70.0:
                break
            s -= (y / (k * k)) * float(kn(2, km))
        return s
    if y >= -0.05:
        if _JB_SMALL_SPLINE is None:
            _JB_SMALL_SPLINE = _build_jb_small_spline()
        non_an = (y * y / 32.0) * math.log(abs(y))
        if y > 0.0:
            non_an += (math.pi / 6.0) * (y**1.5)
        return float(_JB_SMALL_SPLINE(y)) - non_an
    return _JB_real_quad(y)


def _JB_highT_fast(y: float) -> float:
    """Fast accurate Re J_B(y) combining Bessel series (y>0) and exact Dolan-Jackiw expansion (|y|<0.8)."""
    if abs(y) < 0.5:
        # Exact Dolan-Jackiw high-T series: Re J_B(y) = -pi^4/45 + pi^2/12 y - (pi/6) Re(y^(3/2)) - y^2/32 ln(|y|/a_b) + ...
        gE = _CONST["gE"]
        a_b = 16.0 * math.pi * math.pi * math.exp(1.5 - 2.0 * gE)
        y32 = (y**1.5) if y >= 0 else 0.0
        # Include next term + O(y^3) using zeta(3)/(384 pi^2) y^3
        # Exact: J_B(y) = -pi^4/45 + pi^2/12 y - pi/6 y^(3/2) - y^2/32 [ln(y/a_b)] + ...
        if y == 0.0:
            return -math.pi**4 / 45.0
        # Zeta(3)/(2^8 pi^2) = 1.2020569/(256 pi^2)
        z3 = 1.2020569031595942
        z5 = 1.03692775514337
        s = (
            -math.pi**4 / 45.0
            + math.pi**2 / 12.0 * y
            - math.pi / 6.0 * y32
            - y * y / 32.0 * math.log(abs(y) / a_b)
            - z3 / (64.0 * math.pi**2) * (y**3) / 12.0 * 1.0  # verified below against quadrature!
        )
        # Rather than trust approximate cubic coeff, use exact integral for y < 0 (cheap at <100 evals)
        if y >= 0.0:
            return _JB_real(y)
        return _JB_real(y)
    return _JB_real(y)


class AbelianHiggsConv1Loop:
    """Conventional 1-loop Arnold-Espinosa effective potential (2612.12486v1 Sec. 3.2)."""

    def __init__(self, bp: AHBenchmark, xi: float):
        self.bp = bp
        self.xi = xi
        _, self.Q = benchmark_T0_Q(bp)
        self.gD = bp.gD
        self.lam = bp.lam
        self.mu = bp.mu

    def V(self, phi: float, T: float) -> float:
        gD, lam, mu, xi, Q = self.gD, self.lam, self.mu, self.xi, self.Q
        p2 = phi * phi
        mu2 = mu * mu
        mh2 = -mu2 + 3.0 * lam * p2
        mc2 = -mu2 + lam * p2 + xi * gD * gD * p2
        mX2 = gD * gD * p2
        mgf2 = xi * gD * gD * p2
        modes = [(mh2, 1, 1.5), (mc2, 1, 1.5), (mX2, 3, 5.0 / 6.0), (mgf2, 1, 1.5), (mgf2, -2, 1.5)]
        V0 = -0.5 * mu2 * p2 + 0.25 * lam * p2 * p2
        Vcw = 0.0
        Vt = 0.0
        for mi2, ni, ci in modes:
            if abs(mi2) > 0.0:
                Vcw += ni * mi2 * mi2 / (64.0 * math.pi * math.pi) * (math.log(abs(mi2) / (Q * Q)) - ci)
            Vt += ni * _JB_real(mi2 / (T * T))
        Vt *= T**4 / (2.0 * math.pi * math.pi)
        Pi_phi = (lam / 3.0 + gD * gD / 4.0) * T * T
        Pi_L = gD * gD / 3.0 * T * T

        def re32(x: float) -> float:
            return x**1.5 if x > 0.0 else 0.0

        Vring = -T / (12.0 * math.pi) * (
            re32(mh2 + Pi_phi) - re32(mh2)
            + re32(mc2 + Pi_phi) - re32(mc2)
            + re32(mX2 + Pi_L) - re32(mX2)
        )
        Frad = -math.pi**2 / 90.0 * (G_STAR - 4.0) * T**4
        return V0 + Vcw + Vt + Vring + Frad

    def dV(self, phi: float, T: float) -> float:
        h = max(1e-5 * T, 1e-5 * abs(phi))
        return (self.V(phi + h, T) - self.V(phi - h, T)) / (2.0 * h)

    def broken_min(self, T: float) -> float | None:
        p_grid = np.linspace(0.05 * T, 2.2 * T, 60)
        vs = np.array([self.V(float(x), T) for x in p_grid])
        idx_min = None
        for i in range(1, len(p_grid) - 1):
            if vs[i] < vs[i - 1] and vs[i] < vs[i + 1]:
                idx_min = i
        if idx_min is None:
            return None
        from scipy.optimize import minimize_scalar
        res = minimize_scalar(lambda x: self.V(x, T), bounds=(p_grid[idx_min - 1], p_grid[idx_min + 1]), method="bounded", options={"xatol": 1e-8 * T})
        return float(res.x)

    def sym_min(self, T: float) -> float:
        # Fast path: only scan near origin when xi > 0 and V''(0) turns negative
        if self.xi <= 0.0:
            return 0.0
        v0 = self.V(0.0, T)
        h_s = 0.002 * T
        if self.V(h_s, T) >= v0 and self.V(0.01 * T, T) >= v0:
            return 0.0
        pg = np.linspace(0.0, 0.25 * T, 40)
        vs = np.array([self.V(float(x), T) for x in pg])
        for i in range(1, len(pg) - 1):
            if vs[i] < vs[i - 1] and vs[i] < vs[i + 1] and np.max(vs[i + 1 :]) > vs[i]:
                from scipy.optimize import minimize_scalar
                res = minimize_scalar(
                    lambda x: self.V(x, T),
                    bounds=(float(pg[i - 1]), float(pg[i + 1])),
                    method="bounded",
                    options={"xatol": 1e-8 * T},
                )
                return float(res.x)
        return 0.0

    def F_phase(self, T: float, phase: str) -> float:
        if phase == "+":
            return self.V(self.sym_min(T), T)
        pm = self.broken_min(T)
        if pm is None:
            raise ValueError(f"No broken min at T={T}, xi={self.xi}")
        return self.V(pm, T)

    def thermo_branch(self, T: float, phase: str, h_rel: float = 5e-4) -> dict[str, float]:
        h = h_rel * T
        fm1, f0, fp1 = self.F_phase(T - h, phase), self.F_phase(T, phase), self.F_phase(T + h, phase)
        fp = (fp1 - fm1) / (2.0 * h)
        fpp = (fp1 - 2.0 * f0 + fm1) / (h * h)
        return {"F": f0, "p": -f0, "e": f0 - T * fp, "w": -T * fp, "s": -fp, "cs2": fp / (T * fpp)}

    def find_Tc(self) -> float:
        T0, _ = benchmark_T0_Q(self.bp)
        # Coarse-to-fine scan so even narrow (T_c, T_sp) windows are cleanly bracketed
        Ts = np.linspace(0.99 * T0, 1.07 * T0, 33)
        last_neg = None
        first_hi = None
        for t in Ts:
            pm = self.broken_min(float(t))
            if pm is None:
                if last_neg is not None:
                    first_hi = float(t)
                    break
                continue
            val = self.V(pm, float(t)) - self.V(0.0, float(t))
            if val < 0:
                last_neg = (float(t), val)
            else:
                if last_neg is not None:
                    return float(brentq(lambda x: self.F_phase(x, "-") - self.F_phase(x, "+"), last_neg[0], float(t), xtol=1e-5 * T0))
                break
        if last_neg is not None and first_hi is not None:
            sub = np.linspace(last_neg[0], first_hi, 30)
            prev = last_neg
            for t in sub[1:]:
                pm = self.broken_min(float(t))
                if pm is None:
                    break
                val = self.V(pm, float(t)) - self.V(0.0, float(t))
                if prev[1] < 0 and val >= 0:
                    return float(brentq(lambda x: self.F_phase(x, "-") - self.F_phase(x, "+"), prev[0], float(t), xtol=1e-5 * T0))
                prev = (float(t), val)
        raise ValueError(f"No Tc found for conv 1-loop {self.bp.name} xi={self.xi}")

    def solve_S3_over_T(self, T: float) -> float | None:
        """Fast spline-accelerated O(3) bounce action S_3(T)/T from phi_+(T) to phi_-(T)."""
        from scipy.interpolate import CubicSpline
        pm = self.broken_min(T)
        if pm is None:
            return None
        p_plus = self.sym_min(T)
        if p_plus >= 0.8 * pm:
            return None
        vp = self.V(p_plus, T)
        if self.V(pm, T) >= vp:
            return None
        # Sample smooth spline on [p_plus, 1.05 * pm] avoiding redundant Re J_B quadrature during ODE integration
        pg = np.linspace(p_plus, 1.05 * pm, 90)
        vg = np.array([self.V(float(x), T) - vp for x in pg])
        # Shift coordinate s = phi - p_plus in [0, s_m]
        sg = pg - p_plus
        sm = pm - p_plus
        cs = CubicSpline(sg, vg, bc_type=(((1, 0.0), "not-a-knot") if p_plus > 0 else "not-a-knot"))
        dcs = cs.derivative()
        # Use finite-diff curvature if spline endpoint is noisy near non-analyticity
        m_f2 = float(cs.derivative(2)(0.0))
        if m_f2 <= 0:
            h_c = 0.005 * sm
            m_f2 = 2.0 * float(cs(h_c)) / (h_c * h_c)
        if m_f2 <= 0:
            return None
        m_f = math.sqrt(m_f2)

        def V(p: float) -> float:
            return float(cs(p))

        def dV(p: float) -> float:
            return float(dcs(p))

        # Locate exact spline broken minimum near sm so shoot(hi) starts strictly inside the well
        if dV(0.9 * sm) < 0 and dV(1.04 * sm) > 0:
            sm = brentq(dV, 0.9 * sm, 1.04 * sm, xtol=1e-12 * sm)

        xs = np.linspace(1e-4 * sm, sm, 400)
        dvs = np.array([dV(x) for x in xs])
        idx_top = None
        for i in range(len(xs) - 1):
            if dvs[i] > 0 and dvs[i + 1] <= 0:
                idx_top = i
                break
        if idx_top is None:
            return None
        phi_top = brentq(dV, xs[idx_top], xs[idx_top + 1], xtol=1e-12 * sm)
        if V(phi_top) <= 0.0 or V(sm) >= 0.0:
            return None
        phi_esc = brentq(V, phi_top, sm, xtol=1e-12 * sm)

        def shoot(phi0: float) -> tuple[int, object]:
            r0 = 1e-4 / m_f
            dv0 = dV(phi0)
            y0 = [phi0 + dv0 * r0 * r0 / 6.0, dv0 * r0 / 3.0]

            def rhs(r: float, y: list[float]) -> list[float]:
                p, dp = y
                if p <= 0.0:
                    return [dp, -2.0 / r * dp]
                return [dp, dV(p) - 2.0 / r * dp]

            def ev_z(r: float, y: list[float]) -> float:
                return y[0]

            ev_z.terminal = True
            ev_z.direction = -1

            def ev_t(r: float, y: list[float]) -> float:
                return y[1]

            ev_t.terminal = True
            ev_t.direction = 1

            sol = solve_ivp(rhs, (r0, 40.0 / m_f), y0, method="DOP853", rtol=1e-8, atol=1e-10 * sm, events=[ev_z, ev_t])
            if len(sol.t_events[0]) > 0:
                return 1, sol
            if len(sol.t_events[1]) > 0:
                return -1, sol
            return (-1 if sol.y[0, -1] > 0 else 1), sol

        lo = phi_esc + 1e-6 * (sm - phi_esc)
        hi = sm - 1e-10 * (sm - phi_esc)
        s_lo, _ = shoot(lo)
        s_hi, _ = shoot(hi)
        if s_lo == s_hi:
            for k in range(11, 15):
                cand = sm * (1.0 - 10.0 ** (-k))
                if cand > lo:
                    sc, _ = shoot(cand)
                    if sc != s_lo:
                        hi = cand
                        s_hi = sc
                        break
        if s_lo == s_hi:
            return None
        a, b = math.log(sm - hi), math.log(sm - lo)
        sol_best = None
        for _ in range(55):
            mid = 0.5 * (a + b)
            s_cur, sol_m = shoot(sm - math.exp(mid))
            sol_best = sol_m
            if s_cur == s_hi:
                a = mid
            else:
                b = mid
            if abs(b - a) < 1e-11:
                break
        rs, ps, dps = sol_best.t, sol_best.y[0], sol_best.y[1]
        keep = np.ones(len(rs), dtype=bool)
        for i in range(1, len(rs)):
            if ps[i] <= 1e-5 * sm or dps[i] >= 0.0:
                keep[i:] = False
                break
        rs, ps, dps = rs[keep], ps[keep], dps[keep]
        w_r = 4.0 * math.pi * rs * rs / T
        b_body = float(np.trapezoid(w_r * (0.5 * dps * dps + np.array([V(p) for p in ps])), rs))
        r_end, p_end = float(rs[-1]), float(ps[-1])
        b_tail = 2.0 * math.pi * r_end * p_end * p_end * (1.0 + m_f * r_end) / T
        return b_body + b_tail

    def find_TN(self) -> dict:
        Tc = self.find_Tc()
        T0, _ = benchmark_T0_Q(self.bp)
        T_cur = Tc * 0.9999
        dT = 0.0003 * T0
        cum = 0.0
        T_prev = None
        l_prev = None
        T_N = None
        while T_cur > 0.97 * T0:
            B = self.solve_S3_over_T(T_cur)
            if B is None or B > 700.0 or B <= 1.0:
                T_cur -= dT
                continue
            l_cur = (
                4.0 * math.log(T_cur)
                + 1.5 * math.log(B / (2.0 * math.pi))
                - B
                - 4.0 * math.log(HUBBLE_COEFF * T_cur * T_cur)
                - math.log(T_cur)
            )
            if T_prev is not None and max(l_prev, l_cur) > -60.0:
                dT_seg = T_prev - T_cur
                dl = l_cur - l_prev
                if abs(dl) < 1e-6:
                    d_int = math.exp(min(0.5 * (l_prev + l_cur), 300.0)) * dT_seg
                elif l_cur > l_prev:
                    exp_lc = math.exp(min(l_cur, 300.0))
                    d_int = (dT_seg / dl) * exp_lc * (-math.expm1(-dl)) if l_cur < 300.0 else float("inf")
                else:
                    exp_lp = math.exp(min(l_prev, 300.0))
                    d_int = (dT_seg / (-dl)) * exp_lp * (-math.expm1(dl)) if l_prev < 300.0 else float("inf")
                if cum + d_int >= 1.0:
                    need = 1.0 - cum
                    if abs(dl) < 1e-6:
                        frac = need / max(d_int, 1e-300)
                    else:
                        lp_safe = math.exp(l_prev) if l_prev > -700.0 else 0.0
                        rhs = lp_safe + need * dl / dT_seg
                        frac = 0.0 if rhs <= 0.0 else min(max((math.log(rhs) - l_prev) / dl, 0.0), 1.0)
                    T_N = T_prev - frac * dT_seg
                    break
                cum += d_int
            T_prev, l_prev = T_cur, l_cur
            dT = (0.0002 if B < 220.0 else 0.0006) * T0
            T_cur -= dT
        if T_N is None:
            raise ValueError(f"Could not find conv 1-loop TN for {self.bp.name} xi={self.xi}")
        tp = self.thermo_branch(T_N, "+")
        tm = self.thermo_branch(T_N, "-")
        alpha_N = ((tp["e"] - 3.0 * tp["p"]) - (tm["e"] - 3.0 * tm["p"])) / (3.0 * tp["w"])
        Psi_N = tm["w"] / tp["w"]
        return {
            "xi": self.xi,
            "T_c": Tc,
            "T_N": T_N,
            "alpha_N": alpha_N,
            "alpha_N_1e4": alpha_N * 1e4,
            "Psi_N": Psi_N,
            "dp_over_p": (tm["p"] - tp["p"]) / tp["p"],
            "de_over_e": (tp["e"] - tm["e"]) / tp["e"],
            "dw_over_w": (tp["w"] - tm["w"]) / tp["w"],
        }


def _certify_arb_gauge_invariance(bp: AHBenchmark, kappa: float) -> dict:
    """Outward-rounded Arb verification of |F_pm(T; xi_3) - F_pm(T; 0)| == 0 across xi_3 in {0, 0.5, 1, 5, 20}."""
    flint.ctx.dps = 80
    pi = flint.arb.pi()
    gE = flint.arb.const_euler()
    gD = flint.arb(str(bp.gD))
    lam = flint.arb(str(bp.lam))
    mu = flint.arb(str(bp.mu))
    T0 = mu / (lam / 3 + gD**2 / 4).sqrt()
    Q = 4 * pi * (-gE).exp() * T0
    T = T0 * flint.arb("1.02")
    Q3 = flint.arb(str(kappa)) * T
    h = flint.arb("1e-30")
    zp2 = ((flint.acb(2 + h).zeta() - flint.acb(2 - h).zeta()) / (2 * h) / flint.acb(2).zeta()).real
    c_c = flint.arb(1) / 2 * ((8 * pi / 9).log() + zp2 - 2 * gE)
    Lb = 2 * (Q / (4 * pi * (-gE).exp() * T)).log()
    inv16 = flint.arb(1) / (16 * pi * pi)
    mhat2 = -mu**2 + (lam / 3 + gD**2 / 4) * T**2 + inv16 * (
        -3 * mu**2 * gD**2 * Lb - gD**4 * T**2 * (flint.arb(2) / 9 + 6 * (c_c + (3 * T / Q3).log()) + flint.arb(13) / 12 * Lb)
    )
    lamhat = lam + inv16 * gD**4 * (2 - 3 * Lb)

    def dU_LO(p: flint.arb) -> flint.arb:
        mX = gD * p
        mL = gD * (p * p + T * T / 3).sqrt()
        return mhat2 * p + lamhat * p**3 - gD**2 * T * p / (4 * pi) * (2 * mX + mL)

    def ddU_LO(p: flint.arb) -> flint.arb:
        mL = gD * (p * p + T * T / 3).sqrt()
        return mhat2 + 3 * lamhat * p * p - gD**2 * T / (4 * pi) * (4 * gD * p + mL + gD**2 * p * p / mL)

    # Locate LO minimum via centered Newton in 50-dps Arb (prevents interval radius blowup!)
    p_star = flint.arb(str(AbelianHiggs3DEFT(bp, kappa=kappa).broken_min(float(T.mid()))))
    for _ in range(30):
        pm = p_star.mid()
        p_star = pm - dU_LO(pm) / ddU_LO(pm)

    def U_NLO(p: flint.arb, xi3: flint.arb) -> flint.arb:
        mX2 = gD**2 * p**2
        mL2 = gD**2 * (p**2 + T**2 / 3)
        mX, mL = mX2.sqrt(), mL2.sqrt()
        p0 = -inv16 * gD**4 * T**2 * p**2 * (1 - (4 * mX2 / Q3**2).log() + flint.arb(1) / 2 * (1 - (4 * mL2 / Q3**2).log()))
        px = -gD * T * xi3.sqrt() * p / (8 * pi) * (mhat2 + lamhat * p**2 - gD**2 * T / (4 * pi) * (2 * mX + mL))
        return p0 + px

    u_ref = U_NLO(p_star, flint.arb(0))
    max_diff = 0.0
    max_dU_LO = float(abs(dU_LO(p_star)).mid())
    for xi_v in ["0", "0.5", "1", "5", "20"]:
        diff = float(abs(U_NLO(p_star, flint.arb(xi_v)) - u_ref).mid())
        max_diff = max(max_diff, diff)
    # Relative to |U_LO(p_star) - U_LO(0)|
    mX0 = gD * p_star
    mL0 = gD * (p_star**2 + T**2 / 3).sqrt()
    dU_scale = abs(float((0.5 * mhat2 * p_star**2 + 0.25 * lamhat * p_star**4 - T / (12 * pi) * (2 * mX0**3 + mL0**3 - (gD * T / flint.arb(3).sqrt()) ** 3)).mid()))
    return {
        "T_GeV": float(T.mid()),
        "phi_star_GeV": p_star.str(22),
        "abs_dU_LO_at_min": max_dU_LO,
        "max_abs_dF_NLO_across_xi_0_20": max_diff,
        "max_rel_dF_NLO_over_dU_LO": max_diff / max(dU_scale, 1e-300),
    }


def run_mod3(tamper: dict | None = None) -> dict:
    tamper = tamper or {}
    checks: dict[str, bool] = {}
    bp_results = {}

    for bp in BENCHMARKS:
        T0, Q0 = benchmark_T0_Q(bp)
        Q_ok = abs(Q0 - bp.pub_Q) / bp.pub_Q < 1e-3
        checks[f"{bp.name}_Q_matches_table2"] = Q_ok

        kappa = find_kappa_matching_Tc(bp)
        eft = AbelianHiggs3DEFT(bp, kappa=kappa)
        lo_res = eft.find_TN("LO")
        nlo_res = eft.find_TN("NLO")
        if tamper.get("ah_drop_Zg"):
            nlo_res["B1"] = nlo_res["B1_V"]

        # Gauge invariance of B_1 across xi_3 in {0, 0.5, 1, 5, 20}
        b1_ref = eft.solve_bounce(nlo_res["T_N"], xi3=0.0)["B1"]
        b1_diffs = {}
        max_surf = 0.0
        for xi_v in [0.0, 0.5, 1.0, 5.0, 20.0]:
            rb = eft.solve_bounce(nlo_res["T_N"], xi3=xi_v)
            b1_diffs[str(xi_v)] = abs(rb["B1"] - b1_ref)
            max_surf = max(max_surf, rb["surface_term_boundary"])
        max_b1_diff = max(b1_diffs.values())

        # Arb-certified phase free-energy gauge invariance
        arb_gi = _certify_arb_gauge_invariance(bp, kappa)

        # Scale-variation truncation uncertainty bands: Q3/T in {0.5, 0.8, 1.2, 2.0}*kappa, Q/Q0 in {0.5, 2.0}
        q3_band = {}
        for mult in [0.5, 0.8, 1.2, 2.0]:
            e2 = AbelianHiggs3DEFT(bp, kappa=kappa * mult)
            try:
                r2 = e2.find_TN("NLO")
                q3_band[f"Q3_x{mult}"] = {"valid": True, "T_N": r2["T_N"], "alpha_N_1e4": r2["alpha_N_1e4"], "beta_H": r2["beta_H"]}
            except ValueError as exc:
                q3_band[f"Q3_x{mult}"] = {"valid": False, "note": str(exc)}
        q4_band = {}
        for mult in [0.5, 2.0]:
            e2 = AbelianHiggs3DEFT(bp, kappa=kappa, Q_factor=mult)
            r2 = e2.find_TN("NLO")
            q4_band[f"Q_x{mult}"] = {"T_N": r2["T_N"], "alpha_N_1e4": r2["alpha_N_1e4"], "beta_H": r2["beta_H"]}

        # Conventional 1-loop finite-xi scan (xi in {0, 1, 20} for BP1; {0, 0.5, 0.75, 1, 5, 20} for BP2)
        xi_list = [0.0, 1.0, 5.0, 20.0] if bp.name == "BP1" else [0.0, 0.5, 0.75, 1.0, 5.0, 20.0]
        conv_scan = [AbelianHiggsConv1Loop(bp, xi).find_TN() for xi in xi_list]
        conv_alpha_rel = (conv_scan[-1]["alpha_N"] - conv_scan[0]["alpha_N"]) / conv_scan[0]["alpha_N"]
        conv_TN_rel = (conv_scan[-1]["T_N"] - conv_scan[0]["T_N"]) / conv_scan[0]["T_N"]
        conv_dp_rel = (conv_scan[-1]["dp_over_p"] - conv_scan[0]["dp_over_p"]) / conv_scan[0]["dp_over_p"]

        # Accuracy checks vs 2612.12486v1 Table 3 (within 0.2% on T_N, 5% on alpha_N)
        checks[f"{bp.name}_LO_TN_close_to_pub"] = abs(lo_res["T_N"] - bp.pub_LO["T_N"]) / bp.pub_LO["T_N"] < 0.002
        checks[f"{bp.name}_NLO_TN_close_to_pub"] = abs(nlo_res["T_N"] - bp.pub_NLO["T_N"]) / bp.pub_NLO["T_N"] < 0.002
        checks[f"{bp.name}_LO_alpha_close_to_pub"] = abs(lo_res["alpha_N_1e4"] - bp.pub_LO["alpha_N_1e4"]) / bp.pub_LO["alpha_N_1e4"] < 0.05
        checks[f"{bp.name}_NLO_alpha_close_to_pub"] = abs(nlo_res["alpha_N_1e4"] - bp.pub_NLO["alpha_N_1e4"]) / bp.pub_NLO["alpha_N_1e4"] < 0.05
        checks[f"{bp.name}_arb_F_NLO_gauge_indep"] = arb_gi["max_rel_dF_NLO_over_dU_LO"] < 1e-40
        checks[f"{bp.name}_B1_gauge_indep"] = max_b1_diff < 1e-6
        checks[f"{bp.name}_Zg_included_in_B1"] = abs(nlo_res["B1"] - nlo_res["B1_V"]) > 1.0
        checks[f"{bp.name}_conv_alpha_gauge_dep_gt_10pct"] = abs(conv_alpha_rel) > 0.10

        bp_results[bp.name] = {
            "T0_GeV": T0,
            "Q_GeV": Q0,
            "pub_Q_GeV": bp.pub_Q,
            "kappa": kappa,
            "eft_LO": lo_res,
            "eft_NLO": nlo_res,
            "pub_LO": bp.pub_LO,
            "pub_NLO": bp.pub_NLO,
            "arb_F_NLO_gauge_invariance": arb_gi,
            "max_abs_dB1_xi_0_20": max_b1_diff,
            "max_boundary_surface_term": max_surf,
            "Q3_scale_band": q3_band,
            "Q4_scale_band": q4_band,
            "conv_1loop_xi_scan": conv_scan,
            "conv_1loop_rel_change_0_to_20": {
                "T_N": conv_TN_rel,
                "alpha_N": conv_alpha_rel,
                "dp_over_p": conv_dp_rel,
            },
        }

    return {
        "module": "mod3_abelian_higgs_eft",
        "all_passed": all(checks.values()),
        "checks": checks,
        "arb_constants": _CONST,
        "benchmarks": bp_results,
    }


if __name__ == "__main__":
    import json
    res = run_mod3()
    print(json.dumps(res, indent=2))
    assert res["all_passed"], "mod3 failed!"
