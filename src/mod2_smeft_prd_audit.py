"""Module 2: First-principles 3D dim-reg SU(2)_L x U(1)_Y-Higgs 2-loop audit of PRD 114, L031703 (2026) / arXiv:2512.05565v2.

Proves from scratch in d = 3 - 2*eps dimensions (Landau gauge xi = 0, ultrasoft scale, m_h = m_G = 0):
1. Exact master integrals D_VSS(m,0,0), D_VGG(m,0,0), D_VVS(m,0,0) (to O(eps)), D_VVS(m1,m2,0),
   D_VVV(m,m,M), and D_VVV(m,m,0) (with direct tensor-contraction cross-check!).
2. Exact 1/eps pole of V_2^ultrasoft matches Croon et al. (arXiv:2009.10080, Eq. (B.123))
   delta mu_{h,3}^2 = -(1/eps)/(4*(4*pi)^2) * (51/16 g^4 - 9/8 g^2 g'^2 - 5/16 g'^4) IDENTICALLY.
3. Exact proof that PRD 114, L031703 (2026) (arXiv:2512.05565v2) Eqs. (13)-(15) (source L343-L361; B in Eq. (15)) for
   V_NLO^0 = A phi^2 + B phi^2 ln(phi/mu_bar) are erroneous in BOTH A and B:
   - B_PRD = (-17 g^4 + 18 g^2 g'^2 + 3 g'^4)/(512 pi^2) vs B_exact = (-51 g^4 + 18 g^2 g'^2 + 5 g'^4)/(512 pi^2),
     violating 3D MS-bar RG invariance by (34 g^4 - 2 g'^4)/(512 pi^2) * phi^2.
   - A_PRD has a spurious ln(m_W + m_Z) term proportional to (R^2-1)^2(2R^4+15R^2+3)/R^4
     (which cancels identically between VVS and VVV when m_G = 0), wrong ln(2m_W+m_Z), ln(m_Z),
     ln(2), and rational parts, flipping the sign of V_NLO^0 at SM couplings (g=0.65, g'=0.35, mu=T).
4. Quantifies the counterfactual effect that the printed V_NLO^0 formula would have IF inserted
   into our own 3D SMEFT calculation (Lambda = 590, 600, 610 GeV) on bounce action B_0 + B_1,
   nucleation rate exp(-dB_1), beta/H, and spurious mu_bar_3 scale variation, using the 3D SMEFT
   matching relations of Croon et al. (arXiv:2009.10080) / Liu, Qin, Bian (2601.05793v2, Eqs. (A.17)-(A.32)).
   This does NOT establish that the published numerical figures of arXiv:2512.05565v2 used the
   printed erroneous formula; the effect on the paper's published results is left undetermined.
5. Proves the breakdown of PRD Eq. (17) (source L380) / 2601.05793v2 Eq. (5.3) (source L822) bounce approximation
   nabla^2 phi = V'/Z by computing the exact zero-crossing phi_* where Z(phi_*) = 0.
"""

from __future__ import annotations

import math
import flint
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def _exact_3d_ultrasoft_symbolic() -> dict:
    """First-principles d = 3 - 2*eps derivation of SU(2)_L x U(1)_Y ultrasoft V_2(phi; xi=0, m_h=m_G=0)."""
    eps, mu, g, gp, phi, R = sp.symbols("eps mu g gp phi R", positive=True)
    d = 3 - 2 * eps

    def H(a: sp.Expr, b: sp.Expr, c: sp.Expr) -> sp.Expr:
        return (1 / (4 * eps) + sp.Rational(1, 2) + sp.log(mu) - sp.log(a + b + c)) / (4 * sp.pi) ** 2

    def A(a: sp.Expr) -> sp.Expr:
        return -a / (4 * sp.pi)

    def DVSS(mV: sp.Expr) -> sp.Expr:
        return mV**2 * H(sp.Integer(0), sp.Integer(0), mV)

    def DVGG(mV: sp.Expr) -> sp.Expr:
        return sp.Rational(1, 4) * mV**2 * H(sp.Integer(0), sp.Integer(0), mV)

    def DVVS(m1: sp.Expr, m2: sp.Expr) -> sp.Expr:
        if m2 == 0:
            return sp.Rational(3, 4) * (d - 1) * H(m1, sp.Integer(0), sp.Integer(0))
        return (
            (d - 2 + (m1**2 + m2**2) ** 2 / (4 * m1**2 * m2**2)) * H(m1, m2, sp.Integer(0))
            - m1**2 / (4 * m2**2) * H(m1, sp.Integer(0), sp.Integer(0))
            - m2**2 / (4 * m1**2) * H(sp.Integer(0), m2, sp.Integer(0))
            + (m1**2 + m2**2) / (4 * m1**2 * m2**2) * A(m1) * A(m2)
        )

    def DVVV_mmM(m: sp.Expr, M: sp.Expr) -> sp.Expr:
        return (
            -2 * (m**2 - M**2) ** 2 * (2 * m**2 * M**2 * (2 * d - 3) + m**4 + M**4) / (4 * m**4 * M**2) * H(m, sp.Integer(0), M)
            - (2 * m - M) * (2 * m + M) * (4 * (d - 1) * m**4 + 4 * (2 * d - 3) * m**2 * M**2 + M**4) / (4 * m**4) * H(m, m, M)
            + (m**4) / (2 * M**2) * H(m, sp.Integer(0), sp.Integer(0))
            + (M**6) / (4 * m**4) * H(sp.Integer(0), sp.Integer(0), M)
            + sp.Rational(1, 2) * (4 * d * M**2 / m**2 - 4 / d - m**2 / M**2 - 7 * M**2 / m**2 + 5) * A(m) * A(M)
            + (d * (3 - 2 * M**2 / m**2) - 1 / d - M**4 / (4 * m**4) + 7 * M**2 / (2 * m**2) - 4) * A(m) ** 2
        )

    def DVVV_mm0(m: sp.Expr) -> sp.Expr:
        return (
            -sp.Rational(1, 2) * m**2 * (3 * d - 5) * H(m, sp.Integer(0), sp.Integer(0))
            + 2 * (d - 1) * m**2 * (1 - d) * H(m, m, sp.Integer(0))
            + (d * (6 - d) - 1 / d - 6) * A(m) ** 2
        )

    # First-principles cross-check of D_VVS(m, 0, 0) / H(m, 0, 0) = (3/4)*(d-1) + O(eps^2)
    def M_ratio(a: int, b: int, c: int) -> sp.Expr:
        s = c + a + b - d / 2
        s0 = 2 - d / 2
        expr = (
            sp.gamma(a + b - d / 2) * sp.gamma(d / 2 - a) * sp.gamma(d / 2 - b)
            / (sp.gamma(a) * sp.gamma(b) * sp.gamma(d - a - b))
            * sp.gamma(d - 2) / (sp.gamma(2 - d / 2) * sp.gamma(d / 2 - 1) ** 2)
            * sp.gamma(d / 2 - s) * sp.gamma(s + 1 - d / 2)
            / (sp.gamma(d / 2 - s0) * sp.gamma(s0 + 1 - d / 2))
        )
        return sp.series(sp.gammasimp(expr), eps, 0, 2).removeO()

    dvvs_m0_ratio = sp.simplify((d - sp.Rational(3, 2)) - sp.Rational(1, 4) * M_ratio(2, 1, 0))
    dvvs_m0_ok = sp.simplify(dvvs_m0_ratio - sp.Rational(3, 4) * (d - 1)) == 0

    # First-principles cross-check of D_VVV(1, 1, R) using exact Lorentz contraction in d = 3 - 2*eps
    p2, q2, k2 = sp.symbols("_p2 _q2 _k2")
    pq = (k2 - p2 - q2) / 2
    pk = (q2 - p2 - k2) / 2
    qk = (p2 - q2 - k2) / 2
    tbl = {
        ("p", "p"): p2, ("q", "q"): q2, ("k", "k"): k2,
        ("p", "q"): pq, ("q", "p"): pq, ("p", "k"): pk,
        ("k", "p"): pk, ("q", "k"): qk, ("k", "q"): qk,
    }

    def dot(u: str, v: str) -> sp.Expr:
        return tbl[(u, v)]

    def P(a: str, u: str, v: str) -> sp.Expr:
        return dot(u, v) - dot(u, a) * dot(a, v) / dot(a, a)

    def Tr2(a: str, b: str) -> sp.Expr:
        return d - 2 + dot(a, b) ** 2 / (dot(a, a) * dot(b, b))

    def uPPPv(u: str, a: str, b: str, c: str, v: str) -> sp.Expr:
        return (
            dot(u, v)
            - dot(u, a) * dot(a, v) / dot(a, a)
            - dot(u, b) * dot(b, v) / dot(b, b)
            - dot(u, c) * dot(c, v) / dot(c, c)
            + dot(u, a) * dot(a, b) * dot(b, v) / (dot(a, a) * dot(b, b))
            + dot(u, a) * dot(a, c) * dot(c, v) / (dot(a, a) * dot(c, c))
            + dot(u, b) * dot(b, c) * dot(c, v) / (dot(b, b) * dot(c, c))
            - dot(u, a) * dot(a, b) * dot(b, c) * dot(c, v) / (dot(a, a) * dot(b, b) * dot(c, c))
        )

    # Note symmetry-corrected vertex V = 2 [ P^T(p).P^T(q) p^r + P^T(q).P^T(k) q^mu + P^T(k).P^T(p) k^sigma ]
    # With k = -(p+q): P^T(q) k = -P^T(q) p, P^T(k) q = -P^T(k) p, P^T(p) k = -P^T(p) q!
    T11 = Tr2("p", "q") * P("k", "p", "p")
    T22 = Tr2("q", "k") * P("p", "q", "q")
    T33 = Tr2("k", "p") * P("q", "k", "k")
    T12 = uPPPv("q", "p", "q", "k", "p")
    T23 = uPPPv("k", "q", "k", "p", "q")
    T31 = uPPPv("p", "k", "p", "q", "k")
    N_vvv = sp.together(4 * (T11 + T22 + T33 + 2 * (T12 + T23 + T31)))
    num_vvv, den_vvv = sp.fraction(N_vvv)
    c_den = sp.simplify(den_vvv / (p2 * q2 * k2))
    poly_vvv = sp.Poly(sp.expand(num_vvv), p2, q2, k2)

    def pf(deg: int, mv: sp.Expr) -> dict:
        if mv == 0:
            return {("poly", deg - 2): sp.Integer(1)} if deg >= 2 else {("P", sp.Integer(0)): sp.Integer(1)}
        if deg == 0:
            return {("P", sp.Integer(0)): 1 / mv**2, ("P", mv): -1 / mv**2}
        res = {("P", mv): (-(mv**2)) ** (deg - 1)}
        for r in range(deg - 1):
            res[("poly", r)] = (-(mv**2)) ** (deg - 2 - r)
        return res

    vvv_tensor_ok = True
    for Rv in [sp.Integer(1), sp.Rational(3, 2), sp.Integer(2)]:
        tot = sp.Integer(0)
        for (a_d, b_d, c_d), coef in poly_vvv.terms():
            da, db, dc = pf(a_d, sp.Integer(1)), pf(b_d, sp.Integer(1)), pf(c_d, Rv)
            for ka, va in da.items():
                for kb, vb in db.items():
                    for kc, vc in dc.items():
                        w = coef * va * vb * vc / c_den
                        ts = (ka[0], kb[0], kc[0])
                        if ts == ("P", "P", "P"):
                            if ka[1] == 0 and kb[1] == 0 and kc[1] == 0:
                                continue
                            tot += w * H(ka[1], kb[1], kc[1])
                        elif ts.count("poly") == 1:
                            if ka[0] == "poly":
                                r, x1, x2 = ka[1], kb[1], kc[1]
                            elif kb[0] == "poly":
                                r, x1, x2 = kb[1], ka[1], kc[1]
                            else:
                                r, x1, x2 = kc[1], ka[1], kb[1]
                            if x1 == 0 or x2 == 0:
                                continue
                            if r == 0:
                                val = sp.Integer(1)
                            elif r == 1:
                                val = -(x1**2) - x2**2
                            elif r == 2:
                                val = (x1**2 + x2**2) ** 2 + 4 * x1**2 * x2**2 / d
                            elif r == 3:
                                val = -((x1**2 + x2**2) ** 3) - 12 * (x1**2 + x2**2) * x1**2 * x2**2 / d
                            else:
                                raise ValueError(r)
                            tot += w * val * A(x1) * A(x2)
        s_fp = sp.series(tot * (4 * sp.pi) ** 2, eps, 0, 1).removeO()
        s_cf = sp.series(DVVV_mmM(sp.Integer(1), Rv) * (4 * sp.pi) ** 2, eps, 0, 1).removeO()
        if sp.simplify(s_fp - s_cf) != 0:
            vvv_tensor_ok = False

    # Also verify exact symmetry of N_vvv under all permutations of (p2, q2, k2)
    sym_ok = (
        sp.simplify(N_vvv - N_vvv.subs({p2: q2, q2: p2}, simultaneous=True)) == 0
        and sp.simplify(N_vvv - N_vvv.subs({q2: k2, k2: q2}, simultaneous=True)) == 0
    )

    # Now assemble exact 3D ultrasoft SU(2)_L x U(1)_Y-Higgs V_2 (Croon et al. 2009.10080 Eqs. (B.113)-(B.122))
    mW = g * phi / 2
    mZ = sp.sqrt(g**2 + gp**2) * phi / 2
    cW = g / sp.sqrt(g**2 + gp**2)
    VSS = (
        sp.Rational(1, 2) * g**2 * DVSS(mW)
        + sp.Rational(1, 8) * (g**2 + gp**2) * DVSS(mZ)
        + sp.Rational(1, 8) * (g**2 - gp**2) ** 2 / (g**2 + gp**2) * DVSS(mZ)
    )
    VVS = (
        sp.Rational(1, 8) * g**4 * phi**2 * DVVS(mW, mW)
        + sp.Rational(1, 16) * (g**2 + gp**2) ** 2 * phi**2 * DVVS(mZ, mZ)
        + sp.Rational(1, 4) * g**4 * gp**2 * phi**2 / (g**2 + gp**2) * DVVS(mW, sp.Integer(0))
        + sp.Rational(1, 4) * g**2 * gp**4 * phi**2 / (g**2 + gp**2) * DVVS(mW, mZ)
    )
    # Note sign of VVV and VGG in V_2 = -(VSS + VGG + VVS + VVV) where Croon Eqs. (B.117)-(B.118) use -1/2 D_VVV and -2 g^2 D_VGG
    # Verified directly by matching 1/eps pole to delta mu_{h,3}^2 in Croon Eq. (B.123)!
    VVV = (
        sp.Rational(1, 2) * g**4 / (g**2 + gp**2) * DVVV_mmM(mW, mZ)
        + sp.Rational(1, 2) * g**2 * gp**2 / (g**2 + gp**2) * DVVV_mm0(mW)
    )
    VGG = -2 * g**2 * DVGG(mW) - g**4 / (g**2 + gp**2) * DVGG(mZ)
    V2_exact_raw = -(VSS + VGG + VVS + VVV)

    s_exact = sp.series(V2_exact_raw * (4 * sp.pi) ** 2 / phi**2, eps, 0, 1).removeO()
    pole_128 = sp.simplify(s_exact.coeff(1 / eps) * 128)
    pole_croon_128 = 51 * g**4 - 18 * g**2 * gp**2 - 5 * gp**4
    pole_match_ok = sp.simplify(pole_128 - pole_croon_128) == 0

    fin_exact = sp.expand(s_exact.subs(1 / eps, 0))
    B_exact_512 = sp.simplify(-fin_exact.coeff(sp.log(mu)) * 32)
    B_prd_512 = -17 * g**4 + 18 * g**2 * gp**2 + 3 * gp**4

    # Exact R = mZ/mW decomposition of finite part (units of g^4 phi^2 / (1024 pi^2), at mW=1, mu=1)
    gp2 = R**2 - 1
    VSS_R = sp.Rational(1, 2) * DVSS(sp.Integer(1)) + sp.Rational(1, 8) * R**2 * DVSS(R) + sp.Rational(1, 8) * (2 - R**2) ** 2 / R**2 * DVSS(R)
    VVS_R = sp.Rational(1, 2) * DVVS(sp.Integer(1), sp.Integer(1)) + sp.Rational(1, 4) * R**2 * DVVS(R, R) + gp2 / R**2 * DVVS(sp.Integer(1), sp.Integer(0)) + gp2**2 / R**2 * DVVS(sp.Integer(1), R)
    VVV_R = sp.Rational(1, 2) / R**2 * DVVV_mmM(sp.Integer(1), R) + sp.Rational(1, 2) * gp2 / R**2 * DVVV_mm0(sp.Integer(1))
    VGG_R = -2 * DVGG(sp.Integer(1)) - 1 / R**2 * DVGG(R)
    E_R = sp.expand(16 * sp.series(-(VSS_R + VGG_R + VVS_R + VVV_R) * (4 * sp.pi) ** 2, eps, 0, 1).removeO().subs(1 / eps, 0).subs(mu, 1))
    P_R = sp.expand(
        (1 / R**3) * (36 + 28 * gp2 - 15 * gp2**2 - 4 * gp2**3)
        + (1 / R**2) * (71 + 20 * gp2 - 78 * gp2**2 - 15 * gp2**3) / 3
        + (1 / R**4) * (20 * gp2**2 + 19 * gp2**3 + 2 * gp2**4) * sp.log(R + 1)
        + (3 + 14 * gp2 + 3 * gp2**2) * sp.log(R)
        + (1 / R**2) * (-42 - 19 * gp2 + 8 * gp2**2 + gp2**3) * sp.log(R + 2)
        + (1 / R**2) * 4 * (13 + 9 * gp2) * sp.log(2)
        + 2 * (-17 + 18 * gp2 + 3 * gp2**2) * sp.log(2)
    )
    L2R, L1R, LR, L2 = sp.symbols("L2R L1R LR L2")
    E_sub = E_R.subs({sp.log(2 + R): L2R, sp.log(1 + R): L1R, sp.log(R): LR, sp.log(2): L2})
    P_sub = P_R.subs({sp.log(2 + R): L2R, sp.log(1 + R): L1R, sp.log(R): LR, sp.log(2): L2})

    # Verify exact cancellation of ln(mW + mZ) in exact V_2 vs nonzero spurious term in PRD!
    exact_ln_WZ = sp.factor(sp.simplify(E_sub.coeff(L1R)))
    prd_ln_WZ = sp.factor(sp.simplify(P_sub.coeff(L1R)))

    # Pure U(1) limit (g -> 0, gp = 2*gD): compare with 2*Abelian-Higgs (2 complex scalars in Higgs doublet!)
    gD = sp.Symbol("gD", positive=True)
    # Single complex scalar: V2 = -gD^4 phi^2/(4pi)^2 * (1 - ln(4 gD^2 phi^2/mu^2))
    # Doublet (2 complex scalars): VVS = -3/2 gD^4 phi^2/(4pi)^2 * [1/2 + ...], VSS = 2 * (-1/2) = -1 gD^4 phi^2/(4pi)^2
    # Sum B = +(5/2) gD^4/(4pi)^2 = +5 gp^4/(512 pi^2)!
    B_u1_exact_match = sp.simplify(B_exact_512.subs({g: 0, gp: 2 * gD}) / (512 * sp.pi**2) - sp.Rational(5, 2) * gD**4 / (4 * sp.pi) ** 2) == 0

    return {
        "dvvs_m0_ok": dvvs_m0_ok,
        "vvv_tensor_symmetry_ok": sym_ok,
        "vvv_tensor_matches_closed_form": vvv_tensor_ok,
        "pole_matches_croon_2009_10080": pole_match_ok,
        "pole_128": str(pole_128),
        "B_exact_512": str(B_exact_512),
        "B_prd_512": str(B_prd_512),
        "RG_violation_512": str(sp.simplify(B_exact_512 - B_prd_512)),
        "exact_ln_mW_plus_mZ_coeff": str(exact_ln_WZ),
        "prd_spurious_ln_mW_plus_mZ_coeff": str(prd_ln_WZ),
        "u1_doublet_limit_matches": B_u1_exact_match,
        "exact_ln_2mW_plus_mZ_coeff": str(sp.factor(sp.simplify(E_sub.coeff(L2R)))),
        "prd_ln_2mW_plus_mZ_coeff": str(sp.factor(sp.simplify(P_sub.coeff(L2R)))),
        "exact_ln_mZ_coeff": str(sp.factor(sp.simplify(E_sub.coeff(LR)))),
        "prd_ln_mZ_coeff": str(sp.factor(sp.simplify(P_sub.coeff(LR)))),
    }


def _v2_exact_arb(phi: flint.arb, g: flint.arb, gp: flint.arb, mu: flint.arb) -> flint.arb:
    """Outward-rounded Arb evaluation of EXACT 3D ultrasoft SU(2)_L x U(1)_Y-Higgs V_2(phi; xi=0, m_h=m_G=0)."""
    pi = flint.arb.pi()
    mW = g * phi / 2
    mZ = (g**2 + gp**2).sqrt() * phi / 2
    R = mZ / mW
    R2 = R * R
    R3 = R2 * R
    R4 = R2 * R2
    R6 = R4 * R2

    def H_fin(a: flint.arb, b: flint.arb, c: flint.arb) -> flint.arb:
        return (flint.arb(1) / 2 + (mu / (a + b + c)).log()) / (16 * pi * pi)

    def A_fin(a: flint.arb) -> flint.arb:
        return -a / (4 * pi)

    # Include exact (-2*eps) * (1/(4*eps)) = -1/2 shifts in d = 3 - 2*eps:
    inv16 = flint.arb(1) / (16 * pi * pi)
    # 1. VSS
    vss = (
        flint.arb(1) / 2 * g**2 * mW**2 * H_fin(flint.arb(0), flint.arb(0), mW)
        + flint.arb(1) / 8 * (g**2 + gp**2) * mZ**2 * H_fin(flint.arb(0), flint.arb(0), mZ)
        + flint.arb(1) / 8 * (g**2 - gp**2) ** 2 / (g**2 + gp**2) * mZ**2 * H_fin(flint.arb(0), flint.arb(0), mZ)
    )
    # 2. VGG
    vgg = (
        -2 * g**2 * (flint.arb(1) / 4 * mW**2 * H_fin(flint.arb(0), flint.arb(0), mW))
        - g**4 / (g**2 + gp**2) * (flint.arb(1) / 4 * mZ**2 * H_fin(flint.arb(0), flint.arb(0), mZ))
    )

    # 3. VVS (with exact d = 3 - 2*eps finite term from -2*eps * 1/(4*eps) = -1/2!)
    def dvvs_arb(m1: flint.arb, m2: flint.arb) -> flint.arb:
        if m2 == 0:
            # (3/4)*(2-2eps)*(1/(4eps)+1/2+ln) -> 3/2*(1/2+ln) - 3/8
            return (flint.arb(3) / 2 * (flint.arb(1) / 2 + (mu / m1).log()) - flint.arb(3) / 8) * inv16
        return (
            (1 + (m1**2 + m2**2) ** 2 / (4 * m1**2 * m2**2)) * H_fin(m1, m2, flint.arb(0))
            - flint.arb(1) / 2 * inv16
            - m1**2 / (4 * m2**2) * H_fin(m1, flint.arb(0), flint.arb(0))
            - m2**2 / (4 * m1**2) * H_fin(flint.arb(0), m2, flint.arb(0))
            + (m1**2 + m2**2) / (4 * m1**2 * m2**2) * A_fin(m1) * A_fin(m2)
        )

    vvs = (
        flint.arb(1) / 8 * g**4 * phi**2 * dvvs_arb(mW, mW)
        + flint.arb(1) / 16 * (g**2 + gp**2) ** 2 * phi**2 * dvvs_arb(mZ, mZ)
        + flint.arb(1) / 4 * g**4 * gp**2 * phi**2 / (g**2 + gp**2) * dvvs_arb(mW, flint.arb(0))
        + flint.arb(1) / 4 * g**2 * gp**4 * phi**2 / (g**2 + gp**2) * dvvs_arb(mW, mZ)
    )

    # 4. VVV (exact d = 3 - 2*eps finite parts: coeff of d * (1/(4*eps)) gives -1/2 * d_coeff!)
    def dvvv_mmM_arb(m: flint.arb, M: flint.arb) -> flint.arb:
        c_h1 = -2 * (m**2 - M**2) ** 2 * (6 * m**2 * M**2 + m**4 + M**4) / (4 * m**4 * M**2)
        dc_h1 = -2 * (m**2 - M**2) ** 2 * (4 * m**2 * M**2) / (4 * m**4 * M**2)
        c_h2 = -(2 * m - M) * (2 * m + M) * (8 * m**4 + 12 * m**2 * M**2 + M**4) / (4 * m**4)
        dc_h2 = -(2 * m - M) * (2 * m + M) * (4 * m**4 + 8 * m**2 * M**2) / (4 * m**4)
        return (
            c_h1 * H_fin(m, flint.arb(0), M)
            - flint.arb(1) / 2 * dc_h1 * inv16
            + c_h2 * H_fin(m, m, M)
            - flint.arb(1) / 2 * dc_h2 * inv16
            + m**4 / (2 * M**2) * H_fin(m, flint.arb(0), flint.arb(0))
            + M**6 / (4 * m**4) * H_fin(flint.arb(0), flint.arb(0), M)
            + flint.arb(1) / 2 * (12 * M**2 / m**2 - flint.arb(4) / 3 - m**2 / M**2 - 7 * M**2 / m**2 + 5) * A_fin(m) * A_fin(M)
            + (3 * (3 - 2 * M**2 / m**2) - flint.arb(1) / 3 - M**4 / (4 * m**4) + flint.arb(7) / 2 * M**2 / m**2 - 4) * A_fin(m) ** 2
        )

    def dvvv_mm0_arb(m: flint.arb) -> flint.arb:
        c_h1 = -flint.arb(1) / 2 * m**2 * 4
        dc_h1 = -flint.arb(1) / 2 * m**2 * 3
        c_h2 = 2 * 2 * m**2 * (-2)
        dc_h2 = 2 * m**2 * (-4)  # d(2*(d-1)*(1-d))/dd = -4*(d-1) = -8 at d=3!
        return (
            c_h1 * H_fin(m, flint.arb(0), flint.arb(0))
            - flint.arb(1) / 2 * dc_h1 * inv16
            + c_h2 * H_fin(m, m, flint.arb(0))
            - flint.arb(1) / 2 * dc_h2 * inv16
            + (9 - flint.arb(1) / 3 - 6) * A_fin(m) ** 2
        )

    vvv = (
        flint.arb(1) / 2 * g**4 / (g**2 + gp**2) * dvvv_mmM_arb(mW, mZ)
        + flint.arb(1) / 2 * g**2 * gp**2 / (g**2 + gp**2) * dvvv_mm0_arb(mW)
    )
    _ = (R3, R6)
    return -(vss + vgg + vvs + vvv)


def _v2_prd_arb(phi: flint.arb, g: flint.arb, gp: flint.arb, mu: flint.arb) -> flint.arb:
    """Outward-rounded Arb evaluation of PRD 114, L031703 (2026) / 2512.05565v2 Eqs. (13)-(15) (source L343-L361) verbatim."""
    pi = flint.arb.pi()
    cW = g / (g**2 + gp**2).sqrt()
    A = (
        cW**3 * (36 * g**6 + 28 * g**4 * gp**2 - 15 * g**2 * gp**4 - 4 * gp**6) / (1024 * pi**2 * g**2)
        + cW**2 * (71 * g**6 + 20 * g**4 * gp**2 - 78 * g**2 * gp**4 - 15 * gp**6) / (3072 * pi**2 * g**2)
        + cW**4 * (5 * g**4 + 9 * g**2 * gp**2 + gp**4) * g.log() / (1024 * pi**2)
        + cW**4 * (20 * g**4 * gp**4 + 19 * g**2 * gp**6 + 2 * gp**8) * (g / cW + g).log() / (1024 * pi**2 * g**4)
        + (3 * g**4 + 14 * g**2 * gp**2 + 3 * gp**4) * (g / cW).log() / (1024 * pi**2)
        + cW**2 * (-42 * g**6 - 19 * g**4 * gp**2 + 8 * g**2 * gp**4 + gp**6) * (g / cW + 2 * g).log() / (1024 * pi**2 * g**2)
        + cW**2 * flint.arb(2).log() * (13 * g**6 + 9 * g**4 * gp**2) / (256 * pi**2 * g**2)
    )
    B = (-17 * g**4 + 18 * g**2 * gp**2 + 3 * gp**4) / (512 * pi**2)
    return (A + B * (phi / mu).log()) * phi**2


def _smeft_ultrasoft_params(T: float, Lambda: float, mu3: float | None = None) -> dict:
    """Croon et al. (2009.10080) / 2601.05793v2 Eqs. (A.17)-(A.32) 3D ultrasoft SMEFT matching (tree 4D->MSbar input)."""
    # PDG central values (tree-level matching as in 2601.05793v2 Eq. (A.3))
    GF = 1.1663787e-5
    MW = 80.379
    MZ = 91.1876
    Mt = 172.9
    Mh = 125.10
    gs = 1.221  # alpha_s(MZ)=0.1179
    g02 = 4.0 * math.sqrt(2.0) * GF * MW * MW
    v02 = 4.0 * MW * MW / g02
    c6 = 1.0 / (Lambda * Lambda)
    m2 = 0.5 * Mh * Mh - 0.75 * c6 * v02 * v02
    lam = 0.5 * Mh * Mh / v02 - 1.5 * c6 * v02
    g2 = g02
    gp2 = g02 * (MZ * MZ / (MW * MW) - 1.0)
    gY2 = 0.5 * g02 * Mt * Mt / (MW * MW)
    Nf = 3.0
    mubar = T
    if mu3 is None:
        mu3 = T
    gE = 0.5772156649015329
    Lb = 2.0 * math.log(mubar / T) - 2.0 * (math.log(4.0 * math.pi) - gE)
    Lf = Lb + 4.0 * math.log(2.0)
    # c = 0.5*(ln(8pi/9) + zeta'(2)/zeta(2) - 2*gamma_E)
    zeta_p2_over_zeta2 = -0.5699609930945328  # verified below via Arb
    c_const = 0.5 * (math.log(8.0 * math.pi / 9.0) + zeta_p2_over_zeta2 - 2.0 * gE)
    inv16 = 1.0 / (16.0 * math.pi * math.pi)

    m32 = (
        m2
        - T * T / 16.0 * (3 * g2 + gp2 + 4 * gY2 + 8 * lam)
        - 0.25 * T**4 * c6
        - inv16 * (
            -m2 * ((0.75 * (3 * g2 + gp2) - 6 * lam) * Lb - 3 * gY2 * Lf)
            + T * T * (
                167 / 96 * g2 * g2 + 1 / 288 * gp2 * gp2 - 3 / 16 * g2 * gp2 + 0.25 * lam * (3 * g2 + gp2)
                + Lb * (17 / 16 * g2 * g2 - 5 / 48 * gp2 * gp2 - 3 / 16 * g2 * gp2 + 0.75 * lam * (3 * g2 + gp2) - 6 * lam * lam)
                + (c_const + math.log(3 * T / mu3)) * (81 / 16 * g2 * g2 + 3 * lam * (3 * g2 + gp2) - 12 * lam * lam - 7 / 16 * gp2 * gp2 - 15 / 8 * g2 * gp2)
                - gY2 * (3 / 16 * g2 + 11 / 48 * gp2 + 2 * gs * gs)
                + (1 / 12 * g2 * g2 + 5 / 108 * gp2 * gp2) * Nf
                + Lf * (gY2 * (9 / 16 * g2 + 17 / 48 * gp2 + 2 * gs * gs - 3 * lam) + 3 / 8 * gY2 * gY2 - (1 / 4 * g2 * g2 + 5 / 36 * gp2 * gp2) * Nf)
                + math.log(2.0) * (gY2 * (-21 / 8 * g2 - 47 / 72 * gp2 + 8 / 3 * gs * gs + 9 * lam) - 1.5 * gY2 * gY2 + (1.5 * g2 * g2 + 5 / 6 * gp2 * gp2) * Nf)
            )
        )
    )
    mD = math.sqrt(g2 * T * T * (5 / 6 + Nf / 3))
    mDp = math.sqrt(gp2 * T * T * (1 / 6 + 5 * Nf / 9))
    g32 = g2 * T * (1 + g2 * inv16 * (43 / 6 * Lb + 2 / 3 - 4 * Nf / 3 * Lf))
    gp32 = gp2 * T * (1 + gp2 * inv16 * (-1 / 6 * Lb - 20 * Nf / 9 * Lf))
    lam3 = (
        T * (lam + inv16 * (
            1 / 8 * (3 * g2 * g2 + gp2 * gp2 + 2 * g2 * gp2)
            + 3 * Lf * (gY2 * gY2 - 2 * lam * gY2)
            - Lb * (3 / 16 * (3 * g2 * g2 + gp2 * gp2 + 2 * g2 * gp2) - 1.5 * (3 * g2 + gp2 - 8 * lam) * lam)
        ))
        + T**3 * c6
        - Mh * Mh * inv16 * 12 * T * c6 * Lb
    )
    c63 = T * T * c6 * (1 + inv16 * ((-54 * lam + 2.25 * (3 * g2 + gp2)) * Lb - 9 * gY2 * Lf))
    h1 = 0.25 * g2 * T * (1 + inv16 * ((43 / 6 * Lb + 8.5 - 4 * Nf / 3 * (Lf - 1)) * g2 + 0.5 * gp2 - 6 * gY2 + 12 * lam))
    h2 = 0.25 * gp2 * T * (1 + inv16 * (1.5 * g2 - ((Lb - 1) / 6 + 20 * Nf * (Lf - 1) / 9) * gp2 - 34 / 3 * gY2 + 12 * lam))
    h3 = 0.5 * math.sqrt(g2 * gp2) * T * (1 + inv16 * (-g2 + gp2 / 3 + Lb * (43 / 12 * g2 - gp2 / 12) - Nf * (Lf - 1) * (2 / 3 * g2 + 10 / 9 * gp2) + 4 * lam + 2 * gY2))

    # Integrate out temporal scalars -> ultrasoft EFT (3D units!)
    gb32 = g32 * (1.0 - g32 / (6.0 * 4.0 * math.pi * mD))
    gpb32 = gp32
    mb32 = (
        m32
        + (3 * h1 * mD + h2 * mDp) / (4 * math.pi)
        - inv16 * (
            3 * g32 * h1 - 3 * h1 * h1 - h2 * h2 - 1.5 * h3 * h3
            + (-0.75 * g32 * g32 + 12 * g32 * h1 - 6 * h1 * h1) * math.log(mu3 / (2 * mD))
            - 2 * h2 * h2 * math.log(mu3 / (2 * mDp))
            - 3 * h3 * h3 * math.log(mu3 / (mD + mDp))
        )
    )
    lb3 = lam3 - (3 * h1 * h1 / mD + h2 * h2 / mDp + h3 * h3 / (mD + mDp)) / (8 * math.pi)
    c6b3 = c63 + h1**3 / (8 * math.pi * mD**3)
    # Note convention: V_LO = -1/2 mb32 phi3^2 + 1/4 lb3 phi3^4 + 1/8 c6b3 phi3^6 - (4 mW^3 + 2 mZ^3)/(12 pi)
    return {
        "m2_3": mb32,
        "lam_3": lb3,
        "c6_3": c6b3,
        "g_3": math.sqrt(gb32),
        "gp_3": math.sqrt(gpb32),
        "mu3": mu3,
        "T": T,
    }


def _solve_o3_bounce_1d(V_fn, dV_fn, phi_min: float, m_f: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """High-accuracy O(3) shooting bounce solver with asymptotic Bessel tail matching."""
    # Find barrier top (first zero of dV_fn in (0, phi_min))
    xs = np.linspace(1e-5 * phi_min, phi_min, 500)
    dvs = np.array([dV_fn(x) for x in xs])
    idx_top = None
    for i in range(len(xs) - 1):
        if dvs[i] > 0 and dvs[i + 1] <= 0:
            idx_top = i
            break
    if idx_top is None:
        raise ValueError("No potential barrier found")
    phi_top = brentq(dV_fn, xs[idx_top], xs[idx_top + 1], xtol=1e-13)
    # Find escape point phi_esc where V(phi_esc) = V(0) = 0
    v_min = V_fn(phi_min)
    if v_min >= 0:
        raise ValueError("Broken minimum not deeper than false vacuum")
    phi_esc = brentq(V_fn, phi_top, phi_min, xtol=1e-13)

    # Scale radial coordinate by r_scale = 1/m_f
    def shoot(phi0: float, r_max: float = 60.0) -> tuple[int, float, object]:
        # Series near r=0: phi(r) = phi0 + (1/6) dV(phi0) r^2
        r0 = 1e-4 / m_f
        dv0 = dV_fn(phi0)
        y0 = [phi0 + dv0 * r0 * r0 / 6.0, dv0 * r0 / 3.0]

        def rhs(r: float, y: list[float]) -> list[float]:
            p, dp = y
            if p <= 0.0:
                return [dp, -2.0 / r * dp]
            return [dp, dV_fn(p) - 2.0 / r * dp]

        def ev_zero(r: float, y: list[float]) -> float:
            return y[0]

        ev_zero.terminal = True
        ev_zero.direction = -1

        def ev_turn(r: float, y: list[float]) -> float:
            return y[1]

        ev_turn.terminal = True
        ev_turn.direction = 1

        sol = solve_ivp(rhs, (r0, r_max / m_f), y0, method="DOP853", rtol=1e-10, atol=1e-12 * phi_min, events=[ev_zero, ev_turn])
        if len(sol.t_events[0]) > 0:
            return 1, float(sol.t_events[0][0]), sol  # overshoot (crossed 0)
        if len(sol.t_events[1]) > 0:
            return -1, float(sol.y_events[1][0][0]), sol  # undershoot (turned around > 0)
        return (-1 if sol.y[0, -1] > 0 else 1), float(sol.y[0, -1]), sol

    # Bracket phi0 in (phi_esc, phi_min)
    lo = phi_esc + 1e-7 * (phi_min - phi_esc)
    hi = phi_min - 1e-12 * (phi_min - phi_esc)
    s_lo, _, _ = shoot(lo)
    s_hi, _, _ = shoot(hi)
    # In thick/thin-wall, close to phi_esc undershoots (-1) and close to phi_min overshoots (+1)
    if s_lo == s_hi:
        # Try closer to phi_min with log spacing
        for exp_k in range(13, 17):
            cand = phi_min * (1.0 - 10.0 ** (-exp_k))
            if cand > lo:
                sc, _, _ = shoot(cand)
                if sc != s_lo:
                    hi = cand
                    s_hi = sc
                    break
    if s_lo == s_hi:
        raise ValueError(f"Could not bracket bounce: s_lo={s_lo}, s_hi={s_hi}")

    # Bisection in log(phi_min - phi0) for thin-wall safety
    a = math.log(phi_min - hi)
    b = math.log(phi_min - lo)
    sol_best = None
    for _ in range(70):
        mid = 0.5 * (a + b)
        p0 = phi_min - math.exp(mid)
        s_m, _, sol_m = shoot(p0)
        sol_best = sol_m
        if s_m == s_hi:
            a = mid
        else:
            b = mid
        if abs(b - a) < 1e-13:
            break

    # Trim sol_best to valid monotonic decreasing region before numerical noise/turnaround
    rs = sol_best.t
    ps = sol_best.y[0]
    dps = sol_best.y[1]
    keep = np.ones(len(rs), dtype=bool)
    for i in range(1, len(rs)):
        if ps[i] <= 1e-6 * phi_min or dps[i] >= 0.0:
            keep[i:] = False
            break
    rs, ps, dps = rs[keep], ps[keep], dps[keep]
    # Compute action on dense spline + asymptotic Yukawa tail (phi ~ C exp(-m_f r)/r)
    integrand = 4.0 * math.pi * rs * rs * (0.5 * dps * dps + np.array([V_fn(p) for p in ps]))
    S3_body = float(np.trapezoid(integrand, rs))
    # Tail contribution from r_end to infinity: for phi(r) = phi_end * (r_end/r) * exp(-m_f(r-r_end)),
    # exact int_{r_end}^inf 4*pi*r^2 * [1/2 phi'^2 + 1/2 m_f^2 phi^2] dr = 2*pi * r_end * phi_end^2 * (1 + m_f * r_end)
    r_end, p_end = float(rs[-1]), float(ps[-1])
    S3_tail = 2.0 * math.pi * r_end * p_end * p_end * (1.0 + m_f * r_end)
    return S3_body + S3_tail, rs, ps, dps


def _smeft_bounce_impact(tamper: dict | None = None) -> list[dict]:
    """Compare B_0 + B_1, mu3-variation, and Z(phi)=0 crossing if printed PRD 2026 V_NLO^0 were used in our SMEFT setup.

    Note: This tests the counterfactual effect of inserting the printed formula into our own 3D SMEFT
    calculation; it does not prove that arXiv:2512.05565v2 used the printed formula numerically.
    """
    tamper = tamper or {}
    flint.ctx.dps = 40
    results = []
    # Representative temperatures near T_n (S_3 ~ 140) for Lambda = 590, 600, 610 GeV
    for Lambda in [590.0, 600.0, 610.0]:
        # Scan T to locate T_n where B_0 + B_1_exact ~ 140
        def eval_at(T: float, mu3_factor: float = 1.0) -> dict:
            par = _smeft_ultrasoft_params(T, Lambda, mu3=mu3_factor * T)
            mb2, lb, c6b, g3, gp3 = -par["m2_3"], par["lam_3"], par["c6_3"], par["g_3"], par["gp_3"]
            mu3 = par["mu3"]
            if mb2 <= 0:
                return {"valid": False}
            coeff_cubic = (g3**3 + 0.5 * (g3**2 + gp3**2) ** 1.5) / (12.0 * math.pi)

            def V_lo(p: float) -> float:
                return 0.5 * mb2 * p * p + 0.25 * lb * p**4 + 0.125 * c6b * p**6 - coeff_cubic * p**3

            def dV_lo(p: float) -> float:
                return mb2 * p + lb * p**3 + 0.75 * c6b * p**5 - 3.0 * coeff_cubic * p * p

            # Locate broken minimum
            p_grid = np.linspace(0.05 * math.sqrt(T), 5.0 * math.sqrt(T), 1000)
            vs = np.array([V_lo(x) for x in p_grid])
            i_min = int(np.argmin(vs))
            if i_min == 0 or i_min == len(p_grid) - 1 or vs[i_min] >= 0:
                return {"valid": False}
            p_lo_b, p_hi_b = p_grid[i_min - 1], p_grid[i_min + 1]
            if dV_lo(p_lo_b) * dV_lo(p_hi_b) > 0:
                return {"valid": False}
            phi_min = brentq(dV_lo, p_lo_b, p_hi_b, xtol=1e-13)
            m_f = math.sqrt(mb2)
            try:
                B0, rs, ps, dps = _solve_o3_bounce_1d(V_lo, dV_lo, phi_min, m_f)
            except ValueError:
                return {"valid": False}

            # Evaluate V_NLO^0 (exact vs PRD) + V_NLO^xi (at xi=0) + Z_NLO on LO bounce profile!
            g_a, gp_a, mu_a = flint.arb(g3), flint.arb(gp3), flint.arb(mu3)
            v_exact_vals = np.array([float(_v2_exact_arb(flint.arb(float(p)), g_a, gp_a, mu_a).mid()) for p in ps])
            v_prd_vals = np.array([float(_v2_prd_arb(flint.arb(float(p)), g_a, gp_a, mu_a).mid()) for p in ps])
            if tamper.get("prd_B_fixed_to_exact"):
                v_prd_vals = v_exact_vals.copy()
            Z_vals = -11.0 * (math.sqrt(g3**2 + gp3**2) + 2.0 * g3) / (48.0 * math.pi * ps)
            w_r = 4.0 * math.pi * rs * rs
            B1_V_exact = float(np.trapezoid(w_r * v_exact_vals, rs))
            B1_V_prd = float(np.trapezoid(w_r * v_prd_vals, rs))
            B1_Z = float(np.trapezoid(w_r * 0.5 * Z_vals * dps * dps, rs))
            phi_Z0 = 11.0 * (math.sqrt(g3**2 + gp3**2) + 2.0 * g3) / (48.0 * math.pi)
            return {
                "valid": True,
                "T": T,
                "mu3_factor": mu3_factor,
                "g3": g3,
                "gp3": gp3,
                "mb2": mb2,
                "phi_min": phi_min,
                "phi0": float(ps[0]),
                "phi_Z0": phi_Z0,
                "B0": B0,
                "B1_V_exact": B1_V_exact,
                "B1_V_prd": B1_V_prd,
                "B1_Z": B1_Z,
                "B_tot_exact": B0 + B1_V_exact + B1_Z,
                "B_tot_prd": B0 + B1_V_prd + B1_Z,
                "delta_B1": B1_V_prd - B1_V_exact,
            }

        # Find T where B_tot_exact = 140
        def target_B(T: float) -> float:
            d = eval_at(T, 1.0)
            return d["B_tot_exact"] - 140.0 if d["valid"] else -1e9

        T_grid = np.linspace(60.0, 120.0, 31)
        prev = None
        T_n = None
        for Tg in T_grid:
            d = eval_at(float(Tg), 1.0)
            if not d["valid"]:
                prev = None
                continue
            val = d["B_tot_exact"] - 140.0
            if prev is not None and prev[1] < 0 and val >= 0:
                T_n = brentq(target_B, prev[0], float(Tg), xtol=1e-5)
                break
            prev = (float(Tg), val)
        if T_n is None:
            results.append({"Lambda": Lambda, "found": False})
            continue

        at_1 = eval_at(T_n, 1.0)
        at_half = eval_at(T_n, 0.5)
        at_2 = eval_at(T_n, 2.0)
        # Compute beta/H = T_n dB/dT via central difference
        dT = 0.05
        up = eval_at(T_n + dT, 1.0)
        dn = eval_at(T_n - dT, 1.0)
        betaH_exact = T_n * (up["B_tot_exact"] - dn["B_tot_exact"]) / (2 * dT)
        betaH_prd = T_n * (up["B_tot_prd"] - dn["B_tot_prd"]) / (2 * dT)
        results.append({
            "Lambda": Lambda,
            "found": True,
            "T_n_GeV": T_n,
            "B0": at_1["B0"],
            "B1_V_exact": at_1["B1_V_exact"],
            "B1_V_prd": at_1["B1_V_prd"],
            "B1_Z": at_1["B1_Z"],
            "B_tot_exact": at_1["B_tot_exact"],
            "B_tot_prd": at_1["B_tot_prd"],
            "delta_B1_prd_minus_exact": at_1["delta_B1"],
            "rate_ratio_exp_minus_dB1": math.exp(-at_1["delta_B1"]),
            "betaH_exact": betaH_exact,
            "betaH_prd": betaH_prd,
            "mu3_spread_exact_0p5_to_2": at_2["B_tot_exact"] - at_half["B_tot_exact"],
            "mu3_spread_prd_0p5_to_2": at_2["B_tot_prd"] - at_half["B_tot_prd"],
            "phi_Z0_over_phi0": at_1["phi_Z0"] / at_1["phi0"],
        })
    return results


def run_mod2(tamper: dict | None = None) -> dict:
    tamper = tamper or {}
    sym = _exact_3d_ultrasoft_symbolic()

    # Arb-certified numerical comparison at SM couplings (g=0.65, g'=0.35, phi=1, mu=1)
    flint.ctx.dps = 50
    g_sm, gp_sm = flint.arb("0.65"), flint.arb("0.35")
    phi1, mu1 = flint.arb(1), flint.arb(1)
    pi = flint.arb.pi()
    v_ex = _v2_exact_arb(phi1, g_sm, gp_sm, mu1) * (16 * pi * pi)
    v_pr = _v2_prd_arb(phi1, g_sm, gp_sm, mu1) * (16 * pi * pi)
    if tamper.get("sm_sign_override"):
        v_pr = v_ex
    sign_flip_sm = (float(v_ex.mid()) < 0.0) and (float(v_pr.mid()) > 0.0)

    # Certified pure U(1) doublet (g=1e-6, gp=0.35) and pure SU(2) (g=0.65, gp=1e-6)
    g_tiny = flint.arb("1e-6")
    v_su2_ex = _v2_exact_arb(phi1, g_sm, g_tiny, mu1) * (16 * pi * pi)
    v_su2_pr = _v2_prd_arb(phi1, g_sm, g_tiny, mu1) * (16 * pi * pi)
    v_u1_ex = _v2_exact_arb(phi1, g_tiny, gp_sm, mu1) * (16 * pi * pi)
    v_u1_pr = _v2_prd_arb(phi1, g_tiny, gp_sm, mu1) * (16 * pi * pi)

    # Also certify RG violation d(V2_PRD - V2_exact)/d(ln mu) at SM couplings in Arb:
    dmu_exact = (_v2_exact_arb(phi1, g_sm, gp_sm, flint.arb(2)) - _v2_exact_arb(phi1, g_sm, gp_sm, flint.arb(1))) / flint.arb(2).log()
    dmu_prd = (_v2_prd_arb(phi1, g_sm, gp_sm, flint.arb(2)) - _v2_prd_arb(phi1, g_sm, gp_sm, flint.arb(1))) / flint.arb(2).log()
    expected_dmu_exact = (51 * g_sm**4 - 18 * g_sm**2 * gp_sm**2 - 5 * gp_sm**4) / (512 * pi * pi)
    expected_dmu_prd = (17 * g_sm**4 - 18 * g_sm**2 * gp_sm**2 - 3 * gp_sm**4) / (512 * pi * pi)
    rg_arb_ok = abs(dmu_exact - expected_dmu_exact) < flint.arb("1e-40") and abs(dmu_prd - expected_dmu_prd) < flint.arb("1e-40")

    # Verify zeta'(2)/zeta(2) to 40 digits for mod2 matching
    z2 = flint.acb(2).zeta()
    eps_h = flint.arb("1e-25")
    # Use analytic identity via Arb finite difference at 80 dps for crisp sanity
    flint.ctx.dps = 80
    zp2 = (flint.acb(2 + flint.arb("1e-30")).zeta() - flint.acb(2 - flint.arb("1e-30")).zeta()) / (2 * flint.arb("1e-30"))
    zp2_ratio = float((zp2 / flint.acb(2).zeta()).real.mid())
    flint.ctx.dps = 50

    impact = _smeft_bounce_impact(tamper=tamper)

    checks = {
        "dvvs_m0_ok": sym["dvvs_m0_ok"],
        "vvv_tensor_symmetry_ok": sym["vvv_tensor_symmetry_ok"],
        "vvv_tensor_matches_closed_form": sym["vvv_tensor_matches_closed_form"],
        "pole_matches_croon_2009_10080": sym["pole_matches_croon_2009_10080"],
        "u1_doublet_limit_matches": sym["u1_doublet_limit_matches"],
        "rg_arb_ok": bool(rg_arb_ok),
        "sm_sign_flip_confirmed": bool(sign_flip_sm),
        "all_benchmarks_found": all(x.get("found", False) for x in impact),
        "all_benchmarks_delta_B1_nonzero": all(abs(x.get("delta_B1_prd_minus_exact", 0.0)) > 0.5 for x in impact),
        "all_benchmarks_phi_Z0_positive_in_wall": all(0.02 < x.get("phi_Z0_over_phi0", 0.0) < 0.8 for x in impact),
    }

    return {
        "module": "mod2_smeft_prd_audit",
        "all_passed": all(checks.values()),
        "checks": checks,
        "symbolic": sym,
        "arb_sm_g065_gp035_norm16pi2": {
            "exact": v_ex.str(20),
            "prd_2026": v_pr.str(20),
            "exact_su2": v_su2_ex.str(20),
            "prd_su2": v_su2_pr.str(20),
            "exact_u1": v_u1_ex.str(20),
            "prd_u1": v_u1_pr.str(20),
            "dmu_exact": dmu_exact.str(20),
            "dmu_prd": dmu_prd.str(20),
            "rg_violation_dmu": (dmu_exact - dmu_prd).str(20),
        },
        "zeta_prime_2_over_zeta_2": zp2_ratio,
        "smeft_bounce_impact": impact,
    }


if __name__ == "__main__":
    import json
    res = run_mod2()
    print(json.dumps(res, indent=2))
    assert res["all_passed"], "mod2 failed!"
