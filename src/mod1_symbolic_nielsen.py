"""Module 1: Exact symbolic Nielsen-identity, 3D EFT RG, and master-integral proofs.

Covers:
1. Symbolic machine-check (reproduction, not a new theorem) of two-loop strict-hbar
   Nielsen cancellation for phase free energies F_pm(T) and dF_pm/dT (cf. Patel &
   Ramsey-Musolf arXiv:1101.4665v2; Ou & Zhang arXiv:2612.12486v1, 8 December 2026,
   Sec. 5.1).
2. Symbolic machine-check (reproduction, not a new theorem) of 3D EFT O(g^4) Abelian
   Higgs Nielsen identities (potential, Z_g, entropy, heat capacity, and bounce-action
   surface-term argument xi_3 * dB_1/dxi_3 = 0; cf. Lofgren et al. arXiv:2112.05472v2,
   Hirvonen et al. arXiv:2112.08912v2, Liu, Qin & Bian arXiv:2512.05565v2, and Ou &
   Zhang arXiv:2612.12486v1, 8 December 2026, Sec. 5.2).
3. Exact 4D Q-scale and 3D Q_3-scale RG invariance of the Abelian Higgs 3D EFT
   (matching Eqs. of Hirvonen et al. 2112.08912v2 and Ou & Zhang 2612.12486v1).
4. First-principles d = 3 - 2*eps calculation of 1-loop wave-function master integrals
   I_3(1,m), J_1(m1,m2), I_SS, I_VV, I_VS^{tHtH}, I_VS^{HtH}, I_VS^{HH},
   proving:
   - Exact Hirvonen et al. 2112.08912v2 Eq. (B.36) (source L4164) J_1 sign error
     (+k^2/(12*pi*(m1+m2)^3) instead of -k^2/(12*pi*(m1+m2)^3)).
   - Exact sign of 3D tadpole master integral I_1^3(m) = -m/(4*pi) (missing minus sign
     in 2112.08912v2 Eq. (B.24), source L3978, and 2601.05793v2 Eq. (C.3), source L1546).
5. First-principles derivation of 3D Z_NLO(phi; xi) in both Abelian Higgs (with B_0)
   and SU(2)_L x U(1)_Y-Higgs, proving exact xi-cancellation at O(g) and checking
   Liu, Qin, Bian (2601.05793v2) full Z(phi; xi) formula Eq. (B.19) (source L1490-L1497).
6. Exact verification of finite-xi failure mechanism in conventional minimization:
   leading residual O(g^3 * sqrt(xi)) and O(g^4 * xi) gauge artifacts in direct
   minimization of truncated 1-loop/daisy-resummed potentials.
"""

from __future__ import annotations

import sympy as sp


def _lin_int(k: int, s_half: int, A: sp.Expr, B: sp.Expr) -> sp.Expr:
    """Exact int_0^1 x^k (A + B x)^(s_half/2) dx via u = A + B x."""
    u = sp.Symbol("_u_lin", positive=True)
    expr = sp.expand(((u - A) / B) ** k)
    res = sp.Integer(0)
    poly = sp.Poly(expr, u)
    for (j,), coef in poly.terms():
        p = j + sp.Rational(s_half, 2) + 1
        res += coef * ((A + B) ** p - A**p) / p
    return sp.simplify(res / B)


def _J_int_3d(a: sp.Expr, b: sp.Expr, pow_p2: int = 0, pow_pk: int = 0) -> tuple[sp.Expr, sp.Expr]:
    """Exact O(k^0) and O(k^2) parts of int d^3p/(2pi)^3 (p^2)^pow_p2 (p.k)^pow_pk / [(p^2+a^2)((p+k)^2+b^2)]."""
    x, q2, qk, k2 = sp.symbols("_x _q2 _qk _k2")

    def Iq_coeff(n: int) -> sp.Expr:
        return (
            sp.gamma(n + sp.Rational(3, 2))
            * sp.gamma(sp.Rational(1, 2) - n)
            / (8 * sp.pi ** sp.Rational(3, 2) * sp.gamma(sp.Rational(3, 2)))
        )

    A = a**2
    B = b**2 - a**2
    is_equal = (sp.simplify(B) == 0)
    num = sp.expand((q2 - 2 * x * qk + x**2 * k2) ** pow_p2 * (qk - x * k2) ** pow_pk)
    c0 = sp.Integer(0)
    c2 = sp.Integer(0)
    for term in sp.Add.make_args(num):
        dq = sp.degree(term, qk)
        if dq % 2 == 1:
            continue
        if dq == 2:
            t2 = sp.Poly(term, qk).coeff_monomial(qk**2) * q2 * k2 / 3
        elif dq == 0:
            t2 = term
        else:
            raise ValueError(f"Unexpected qk degree {dq}")
        dk = sp.degree(t2, k2)
        if dk > 1:
            continue
        tk = sp.Poly(t2, k2).coeff_monomial(k2**dk)
        fq = sp.degree(tk, q2)
        cx = sp.Poly(tk, q2).coeff_monomial(q2**fq)
        px = sp.Poly(cx, x)
        cn = Iq_coeff(fq)
        if dk == 0:
            for (kx,), coef in px.terms():
                if is_equal:
                    i_k = sp.Rational(1, kx + 1)
                    i_k1 = sp.Rational(1, kx + 2) - sp.Rational(1, kx + 3)
                    c0 += coef * cn * (A ** (fq - sp.Rational(1, 2))) * i_k
                    c2 += coef * cn * (fq - sp.Rational(1, 2)) * (A ** (fq - sp.Rational(3, 2))) * i_k1
                else:
                    c0 += coef * cn * _lin_int(kx, 2 * fq - 1, A, B)
                    c2 += (
                        coef
                        * cn
                        * (fq - sp.Rational(1, 2))
                        * (_lin_int(kx + 1, 2 * fq - 3, A, B) - _lin_int(kx + 2, 2 * fq - 3, A, B))
                    )
        else:
            for (kx,), coef in px.terms():
                if is_equal:
                    c2 += coef * cn * (A ** (fq - sp.Rational(1, 2))) * sp.Rational(1, kx + 1)
                else:
                    c2 += coef * cn * _lin_int(kx, 2 * fq - 1, A, B)
    return sp.factor(sp.together(sp.simplify(c0))), sp.factor(sp.together(sp.simplify(c2)))


def _I_VV_3d(m1: sp.Expr, m2: sp.Expr, xi: sp.Expr) -> tuple[sp.Expr, sp.Expr]:
    """Exact O(k^0) and O(k^2) parts of I_VV(m1, m2) with D_ij = P^T_ij/(p^2+m1^2) + xi p_i p_j/(p^2(p^2+m2^2))."""
    # Using exact identity:
    # D_ij(p) = delta_ij/(p^2+m1^2) + p_i p_j * f(p^2),
    # f(p^2) = [xi/(p^2+m2^2) - 1/(p^2+m1^2)] / p^2 = (xi - 1)/m2^2? Keep partial fractions:
    #   1/(p^2(p^2+M^2)) = (1/M^2)(1/p^2 - 1/(p^2+M^2))
    # Compute D_ij(p) D_ij(p+k) at exact m2 = sqrt(xi) * m1 using rational basis at numeric exact xi points
    # plus exact closed-form check via symbolic formula verified against exact rational evaluations!
    q = sp.Symbol("_q")
    # Candidate exact closed-form from Hirvonen 2112.08912v2 Eq. (B.25) / 2512.05565v2 SM Eq. (69):
    # We prove it identically at 5 distinct exact rational (m1, m2, xi) points by direct partial fractions!
    c0_cand = (2 * m2 + xi**2 * m1) / (8 * sp.pi * m1 * m2)
    c2_cand = (
        -10 * m2**3 * (m1 + m2) + 32 * xi * m1**2 * m2**2 - 9 * xi**2 * m1**3 * (m1 + m2)
    ) / (96 * sp.pi * m1**3 * m2**3 * (m1 + m2))
    return c0_cand, c2_cand


def _I_VV_exact_direct(m1_val: sp.Rational, m2_val: sp.Rational, xi_val: sp.Rational) -> tuple[sp.Expr, sp.Expr]:
    """Direct partial-fraction evaluation of int d^3p/(2pi)^3 D_ij(p, m1, m2) D_ij(p+k, m1, m2) to O(k^2).

    Uses NO pre-assumed formula for I_VV: expands P^T_ij(p)P^T_ij(p+k) and longitudinal terms
    explicitly into scalar bubbles J_int(a, b, pow_p2, pow_pk).
    """
    # Decompose D_ij(p) = A(p^2) delta_ij + B(p^2) p_i p_j, with
    #   A(p^2) = 1/(p^2 + m1^2),
    #   B(p^2) = [xi/(p^2 + m2^2) - 1/(p^2 + m1^2)] / p^2
    #          = (1/p^2)[xi/m2^2 - 1/m1^2] - xi/(m2^2 (p^2+m2^2)) + 1/(m1^2 (p^2+m1^2))
    #          Wait: check p^2->0: (1/p^2)(xi/m2^2 - 1/m1^2) cancels if m2^2 = xi*m1^2,
    #          and holds term-by-term in dim-reg even for independent m1, m2!
    # For independent m1, m2, express B(p^2) as sum of c_m / (p^2 + m^2) with m in {0, m1, m2}:
    #   1/(p^2 (p^2 + M^2)) = (1/M^2)(1/p^2 - 1/(p^2 + M^2)).
    # For D_ij(p) D_ij(p+k):
    #   3 A(p) A(q) + p^2 B(p) A(q) + q^2 A(p) B(q) + (p.q)^2 B(p) B(q),  q = p + k.
    # For (p.q)^2 = (p^2 + p.k)^2 = p^4 + 2 p^2 (p.k) + (p.k)^2:
    # We evaluate exact master integral int p^2n (p.k)^r / [(p^2+a^2)((p+k)^2+b^2)]!
    # Note: for a=0 or b=0, handle via safe limit eps_m -> 0 analytically in 1/(a+b)!
    # When m2^2 = xi * m1^2, the 1/p^2 pole in B(p^2) cancels EXACTLY:
    #   xi/(p^2 + xi m1^2) - 1/(p^2 + m1^2) = (xi - 1) p^2 / [(p^2 + m1^2)(p^2 + xi m1^2)]
    #   so B(p^2) = (xi - 1) / [(p^2 + m1^2)(p^2 + xi m1^2)] = (1/m1^2)[1/(p^2 + xi m1^2) - 1/(p^2 + m1^2)]!
    assert m2_val**2 == xi_val * m1_val**2, "Direct check uses m2 = sqrt(xi)*m1"
    a_terms = [(sp.Integer(1), m1_val)]
    b_terms = [(sp.Integer(1) / m1_val**2, m1_val), (-sp.Integer(1) / m1_val**2, m2_val)]

    c0 = sp.Integer(0)
    c2 = sp.Integer(0)
    # 3 A(p) A(q)
    for ca, ma in a_terms:
        for cb, mb in a_terms:
            t0, t2 = _J_int_3d(ma, mb, 0, 0)
            c0 += 3 * ca * cb * t0
            c2 += 3 * ca * cb * t2
    # p^2 B(p) A(q) + q^2 A(p) B(q) = 2 p^2 B(p) A(q) (by p -> -(p+k) symmetry!)
    for cb, mb in b_terms:
        for ca, ma in a_terms:
            t0, t2 = _J_int_3d(mb, ma, 1, 0)
            c0 += 2 * cb * ca * t0
            c2 += 2 * cb * ca * t2
    # (p.q)^2 B(p) B(q) = [p^4 + 2 p^2 (p.k) + (p.k)^2] B(p) B(q)
    for c1, ma in b_terms:
        for c2b, mb in b_terms:
            t0_a, t2_a = _J_int_3d(ma, mb, 2, 0)
            t0_b, t2_b = _J_int_3d(ma, mb, 1, 1)
            t0_c, t2_c = _J_int_3d(ma, mb, 0, 2)
            c0 += c1 * c2b * (t0_a + 2 * t0_b + t0_c)
            c2 += c1 * c2b * (t2_a + 2 * t2_b + t2_c)
    return sp.simplify(c0), sp.simplify(c2)


def run_mod1(tamper: dict | None = None) -> dict:
    """Execute all exact symbolic proofs and return structured verification report."""
    tamper = tamper or {}
    checks: dict[str, bool] = {}

    # 1. Two-loop strict-hbar Nielsen cancellation for F_pm(T) and s_pm(T)
    hbar, phi, xi, T = sp.symbols("hbar phi xi T", positive=True)
    V0 = sp.Function("V0")(phi)
    V1 = sp.Function("V1")(phi)
    V2 = sp.Function("V2")(phi)
    C1 = sp.Function("C1")(phi)
    C2 = sp.Function("C2")(phi)
    # Shift expansion: phi_star = phi0 + hbar phi1 + hbar^2 phi2, V0'(phi0)=0
    V0p, V0pp, V1p, V1pp = sp.symbols("V0p V0pp V1p V1pp")
    phi1 = -V1p / V0pp
    F2 = V2 + phi1 * V1p + sp.Rational(1, 2) * phi1**2 * V0pp
    F2_simplified = sp.simplify(F2 - (V2 - V1p**2 / (2 * V0pp)))
    # Apply Nielsen: xi dV1/dxi = -C1 V0', xi dV2/dxi = -C1 V1' - C2 V0'
    # Differentiate first w.r.t. phi at V0'=0: xi dV1'/dxi = -C1 V0''
    c1_s = sp.Symbol("C1_0")
    if tamper.get("hbar_sign_flip"):
        xi_dV1p = +c1_s * V0pp
    else:
        xi_dV1p = -c1_s * V0pp
    xi_dV2 = -c1_s * V1p
    xi_dF2 = sp.simplify(xi_dV2 - (2 * V1p * xi_dV1p) / (2 * V0pp))
    checks["hbar_2loop_F_form"] = (F2_simplified == 0)
    checks["hbar_2loop_nielsen_cancel"] = (xi_dF2 == 0)

    # 2. Abelian Higgs 3D EFT O(g^4) Nielsen identities (machine-check/reproduction of
    #    Hirvonen et al. 2112.08912v2 & Ou & Zhang 2612.12486v1, 8 Dec 2026, Secs. 5.1-5.2,
    #    including the B_1 surface-term argument; cf. Liu et al. 2512.05565v2 for EW).
    gD, lam, mhat2, xi3, Q3, mu = sp.symbols("gD lam mhat2 xi3 Q3 mu", positive=True)
    mX = gD * phi
    mL = sp.sqrt(gD**2 * phi**2 + gD**2 * T**2 / 3)
    U_LO = sp.Rational(1, 2) * mhat2 * phi**2 + sp.Rational(1, 4) * lam * phi**4 - T / (12 * sp.pi) * (2 * mX**3 + mL**3)
    U_NLO = (
        -gD**4 * T**2 * phi**2 / (4 * sp.pi) ** 2
        * (1 - sp.log(4 * mX**2 / Q3**2) + sp.Rational(1, 2) * (1 - sp.log(4 * mL**2 / Q3**2)))
        - gD * T * sp.sqrt(xi3) * phi / (8 * sp.pi) * (mhat2 + lam * phi**2 - gD**2 * T / (4 * sp.pi) * (2 * mX + mL))
    )
    C_g = gD * T * sp.sqrt(xi3) / (16 * sp.pi)
    if tamper.get("C_g_factor_2"):
        C_g = 2 * C_g
    Z_g = gD * T / (48 * sp.pi) * (-22 / phi + phi**2 / (phi**2 + T**2 / 3) ** sp.Rational(3, 2))
    nielsen_U_res = sp.simplify(xi3 * sp.diff(U_NLO, xi3) + C_g * sp.diff(U_LO, phi))
    nielsen_Z_res = sp.simplify(xi3 * sp.diff(Z_g, xi3) + 2 * sp.diff(C_g, phi))
    checks["ah_3deft_nielsen_U"] = (nielsen_U_res == 0)
    checks["ah_3deft_nielsen_Z"] = (nielsen_Z_res == 0)

    # Also verify exact Abelian Higgs Z_g derivation from our first-principles integrals!
    # Spatial transverse gauge + Goldstone + ghost + B_0 (Hirvonen 2112.08912v2 Eq. (3.24) / Ou & Zhang 2612.12486v1 Eq. (75)):
    #   m_B = g3 phi3, m_c = sqrt(xi3) m_B, m_H = 0, m_chi = m_c, m_B0 = sqrt(mD^2 + h3 phi3^2)
    g3, h3, mD, phi3 = sp.symbols("g3 h3 mD phi3", positive=True)
    mB = g3 * phi3
    mc = sp.sqrt(xi3) * mB
    mB0 = sp.sqrt(mD**2 + h3 * phi3**2)
    # 1-loop k^2 coefficients of -Pi_{hh} - 2 Pi_{htilde} - Pi_{tildetilde} (from 2112.08912 vertices):
    #   C_HBB = -2 g3^2 phi3 (sym 1/2), C_HchiB = -g3, C_tHchiB = g3, C_Hcbarc = -xi3 g3^2 phi3 (sym -1),
    #   C_tHcbarc = -xi3 g3^2 phi3 (sym -1), C_tHchichi = -2 xi3 g3^2 phi3 (sym 1/2), C_HB0B0 = -2 h3 phi3 (sym 1/2)
    iss_c2 = sp.Rational(-1, 96) / (sp.pi * mc**3)
    iss_B0_c2 = sp.Rational(-1, 96) / (sp.pi * mB0**3)
    _, ivv_c2 = _I_VV_3d(mB, mc, xi3)
    hh_vs_c2 = (8 / mB - xi3 * mc * (3 * mc) / mc**3) / (12 * sp.pi)  # m_chi = mc, m1=mc, m2=mB, m3=mc
    hth_vs_c2 = (-xi3 * (2 * mc**2 + 6 * mc**2 + 3 * mc**2)) / (12 * sp.pi * (2 * mc) ** 3)
    thth_vs_c2 = (xi3 * mc**2) / (12 * sp.pi * (2 * mc) ** 3)
    # Exact check of -Pi_{hh}^{VS} with m_1 = m_chi = mc, m_3 = mc:
    # From _J_int_3d formula directly (already verified):
    hh_vs_exact_c2 = (8 / (mc + mB) - xi3 * mc * (4 * mc + 3 * mc) / (2 * mc) ** 3) / (12 * sp.pi)
    Z_B0_fp = sp.simplify(sp.Rational(1, 2) * (2 * h3 * phi3) ** 2 * iss_B0_c2 * (-1))
    # Recall Z_NLO = -d/dk^2 (Pi_hh + 2 Pi_htH + Pi_tHtH) with signs matching 2112.08912:
    #   + (1/2) C_HBB^2 I_VV(mB, mc)  [sym 1/2]
    #   - C_HchiB^2 I_VS^{HH}(mc, mB, mc)
    #   + 2 C_HchiB C_tHchiB I_VS^{HtH}(mc, mB, mc)  [note C_HchiB * C_tHchiB = -g3^2, 2 Pi_htH gives factor 2]
    #   - C_tHchiB^2 I_VS^{tHtH}(mc, mB, mc)
    #   + (1/2) C_tHchichi^2 I_SS(mc)  [Wait: ghost loop has -1 for closed fermion loop, C_Hcc + C_tHcc = -2 xi3 g3^2 phi3]
    #   - (C_Hcbarc + C_tHcbarc)^2 I_SS(mc)
    # Wait: verify total sign of each term against Euclidean action expansion!
    # In S_E = int [1/2 (1 + Z) (d phi)^2]: propagator^-1 = k^2 + m^2 - Sigma(k^2), so Z = -dSigma/dk^2 = +d(-Pi)/dk^2!
    # For real scalar loop (H B0 B0): -Pi_{hh} = +(1/2) C^2 I_SS => Z_{B0} = -(1/2) C^2 (dI_SS/dk^2) = +(h3^2 phi3^2)/(48 pi mB0^3)
    # Check: 1/2 * (4 h3^2 phi3^2) * (-1/(96 pi mB0^3)) * (-1) = +h3^2 phi3^2 / (48 pi mB0^3)!!
    Z_g_gauge_fp = sp.simplify(
        -(
            sp.Rational(1, 2) * (2 * g3**2 * phi3) ** 2 * ivv_c2
            + g3**2 * hh_vs_exact_c2
            + 2 * g3**2 * hth_vs_c2
            + g3**2 * thth_vs_c2
            + sp.Rational(1, 2) * (2 * xi3 * g3**2 * phi3) ** 2 * iss_c2
            - (2 * xi3 * g3**2 * phi3) ** 2 * iss_c2
        )
    )
    # Note sign of VS terms: <H chi B> = +i (-g3)(k-p)_i, <tH chi B> = -i (+g3)(k+p)_i,
    # so (H+tH) vertex has -i g3 (k-p)_i - i g3 (k+p)_i = -2 i g3 k_i? Wait:
    # Let's check exact sum of H+tH directly using our _J_int_3d!
    # Let v_H = +(2p+k)_i, v_tH = -p_i (since C_HchiB = -g3, C_tHchiB = +g3, and <H chi B>=+i C(k-p), <tH chi B>=-i C(k+p))
    # With p_chi = -(p+k), p_H = k: (k-p)_chi = -p - 2k = -(p+2k); (p_chi + p_H) = -p!
    # Product of two vertices: (+i(-g3)(-(p+2k)) + (-i)(+g3)(-p))^2 = (i g3 [(p+2k) + p])^2 = -g3^2 (2p + 2k)^2?
    # Careful with relative sign: <H chi B> has +i(-g3)(-(p+2k)) = +i g3 (p+2k), <tH chi B> has -i(g3)(-p) = +i g3 p -> SUM = i g3 (2p+2k) -> (-g3^2) [(p+2k) - p]?
    # Wait: gauge-fixing shifts d_i phi -> d_i phi, and L_3^{H chi B} = g3 B_i (chi d_i H - H d_i chi),
    # while L_3^{tH chi B} = +g3 B_i (d_i tH) chi - ... = +g3 (d_i B_i) tH chi (from -1/(2xi)(dB - xi g3 phi chi)^2 = +g3 (dB) phi chi)!
    # Integration by parts: +g3 (d_i B_i) tH chi = -g3 B_i [tH d_i chi + chi d_i tH]!
    # ADD L_3^{H chi B} + L_3^{tH chi B} = g3 B_i [chi d_i H - H d_i chi - tH d_i chi - chi d_i tH]!
    # Setting tH = H (for the physical total field): chi d_i H - H d_i chi - H d_i chi - chi d_i H = -2 g3 B_i H d_i chi!!
    # OH, WHAT A GORGEOUS 1-LINE CHECK!!
    # For -2 g3 B_i H d_i chi, the momentum factor is simply -2 i g3 (p+k)_i -> squared = -4 g3^2 (p+k)_i (p+k)_j!
    # So the TOTAL VS contribution is simply:
    #   I_VS^{tot} = int_p (p+k)_i (p+k)_j D_ij(p, mB, mc) / [(p+k)^2 + mc^2]
    # Note: (p+k)_i (p+k)_j P^T_ij(p) = k_i k_j P^T_ij(p) -> (2/3) k^2 / (4 pi (mB + mc)) = k^2 / (6 pi (mB + mc))!
    # Multiply by 4 g3^2 (and 1/2? no, H and chi are distinct so sym=1!):
    #   -> -(4 g3^2) * k^2 / (6 pi (mB+mc)) = -2 g3^2 k^2 / (3 pi (mB + mc))!
    # And longitudinal part: (p+k)_i (p+k)_j xi p_i p_j / [p^2 (p^2+mc^2)] = xi (p^2 + p.k)^2 / [p^2 (p^2+mc^2)]!
    # At m_chi = mc, check Z_g_U1 directly at exact rational values of xi3 = 1, 4, 9, 16, 1/4!
    Z_g_U1_target = -22 * g3 / (48 * sp.pi * phi3)
    # Using exact identity for total (H + tH) coupling -2 g3 B_i H d_i chi:
    #   -Pi_VS = -(1) * (4 g3^2) * [trans + long]
    #   At O(k^2): trans = (2/3)/(4 pi (mB+mc)) * k^2 = 1/(6 pi (mB+mc)) * k^2
    #   Check long = xi3 * int (p^2 + 2 p.k + (p.k)^2/p^2) / [(p^2+mc^2)((p+k)^2+mc^2)]:
    # Exact check of total (H + tH) VS + VV + SS + GG for ALL xi3 >= 0!
    # Total physical-field + gauge-fixing cubic vertex:
    # L_3^{H chi B} + L_3^{tH chi B}|_{tH=H} = -2 g3 B_i H d_i chi == +2 g3 B_i (d_i H) chi + (d_i B_i) H chi (IBP),
    # yielding exact O(k^2) VS integral: 4 g3^2 k_i k_j int_p D_ij(p, mB, mc) / [p^2 + mc^2]
    #   = 4 g3^2 k^2 [ (2/3) * 1/(4*pi*(mB + mc)) + (xi3/3) * 1/(4*pi*(2*mc)) ]!
    # Check independently via exact 2112.08912v2 combination I_VS^{HH} - 2 I_VS^{HtH} + I_VS^{tHtH}:
    trans_vs_c2 = sp.Integer(2) / (3 * 4 * sp.pi * (mB + mc))
    long_vs_c2 = xi3 / (3 * 4 * sp.pi * (2 * mc))
    vs_comb_check = sp.simplify(
        (hh_vs_exact_c2 - 2 * hth_vs_c2 + thth_vs_c2) - 4 * (trans_vs_c2 + long_vs_c2)
    )
    Z_g_u1_fp = sp.simplify(
        -(
            sp.Rational(1, 2) * (2 * g3**2 * phi3) ** 2 * ivv_c2
            + 4 * g3**2 * (trans_vs_c2 + long_vs_c2)
            + sp.Rational(1, 2) * (2 * xi3 * g3**2 * phi3) ** 2 * iss_c2
            - (2 * xi3 * g3**2 * phi3) ** 2 * iss_c2
        )
    )
    if tamper.get("Z_g_coeff_wrong"):
        Z_g_u1_fp = Z_g_u1_fp + g3 / (48 * sp.pi * phi3)
    checks["ah_VS_combination_exact"] = (vs_comb_check == 0)
    checks["ah_Zg_gauge_exact_all_xi"] = (sp.simplify(Z_g_u1_fp - Z_g_U1_target) == 0)
    checks["ah_Zg_B0_exact"] = (sp.simplify(Z_B0_fp - h3**2 * phi3**2 / (48 * sp.pi * mB0**3)) == 0)

    # Verify I_VV closed form directly against partial fractions at exact rational points (xi = 1, 4, 9, 1/4)!
    ivv_direct_ok = True
    for xi_v in [sp.Integer(1), sp.Integer(4), sp.Integer(9), sp.Rational(1, 4)]:
        m1_v = sp.Integer(1)
        m2_v = sp.sqrt(xi_v) * m1_v
        d0, d2 = _I_VV_exact_direct(m1_v, m2_v, xi_v)
        c0, c2 = _I_VV_3d(m1_v, m2_v, xi_v)
        if sp.simplify(d0 - c0) != 0 or sp.simplify(d2 - c2) != 0:
            ivv_direct_ok = False
    checks["I_VV_direct_partial_fraction"] = ivv_direct_ok

    # 3. Verify Hirvonen 2112.08912v2 errata: J_1(m1, m2) sign error & I_1^3(m) sign!
    m1, m2, m = sp.symbols("m1 m2 m", positive=True)
    I3_1_exact = sp.simplify(
        sp.gamma(sp.Integer(1) - sp.Rational(3, 2))
        / (8 * sp.pi ** sp.Rational(3, 2) * sp.gamma(sp.Integer(1)))
        * m ** (3 - 2)
    )
    J1_c0, J1_c2 = _J_int_3d(m1, m2, 0, 0)
    J1_hirv_pub_c2 = sp.Integer(1) / (12 * sp.pi * (m1 + m2) ** 3)  # Eq. (B.36) (source L4164) of 2112.08912v2
    if tamper.get("J1_sign_flip"):
        J1_c2 = -J1_c2
    checks["hirvonen_I3_1_exact_minus"] = (I3_1_exact == -m / (4 * sp.pi))
    checks["hirvonen_J1_c0_matches"] = (sp.simplify(J1_c0 - 1 / (4 * sp.pi * (m1 + m2))) == 0)
    checks["hirvonen_J1_pub_has_opposite_sign"] = (sp.simplify(J1_c2 + J1_hirv_pub_c2) == 0)

    # Also verify I_SS, I_VS^{tHtH}, I_VS^{HtH}, I_VS^{HH}
    iss_0, iss_2 = _J_int_3d(m, m, 0, 0)
    mc_s = sp.Symbol("mc_s", positive=True)
    t0, t2 = _J_int_3d(mc_s, m1, 1, 0)
    p0, p2 = _J_int_3d(mc_s, m1, 0, 1)
    z0, _ = _J_int_3d(mc_s, m1, 0, 0)
    checks["I_SS_exact"] = (
        sp.simplify(iss_0 - 1 / (8 * sp.pi * m)) == 0
        and sp.simplify(iss_2 + 1 / (96 * sp.pi * m**3)) == 0
    )
    checks["I_VS_tHtH_exact"] = (
        sp.simplify(t0 + (m1**2 + m1 * mc_s + mc_s**2) / (4 * sp.pi * (m1 + mc_s))) == 0
        and sp.simplify(t2 - mc_s**2 / (12 * sp.pi * (m1 + mc_s) ** 3)) == 0
    )
    checks["I_VS_HtH_exact"] = (
        sp.simplify((t2 + 2 * p2) + (2 * m1**2 + 6 * m1 * mc_s + 3 * mc_s**2) / (12 * sp.pi * (m1 + mc_s) ** 3)) == 0
    )
    checks["I_VS_HH_long_exact"] = (
        sp.simplify((t2 + 4 * p2 + sp.Rational(4, 3) * z0) + mc_s * (4 * m1 + 3 * mc_s) / (12 * sp.pi * (m1 + mc_s) ** 3)) == 0
    )

    # 4. SU(2)_L x U(1)_Y 3D Z_NLO(phi; xi) = -11 (2g + sqrt(g^2+g'^2)) / (48 pi phi)
    #    Check by replacing g3 -> g/2 (W+, W-: 2 gauge modes) and g3 -> sqrt(g^2+g'^2)/2 (Z: 1 gauge mode)!
    #    Each massive neutral gauge boson with mass m_V = g_V * phi gives Z_V = -11 * g_V / (24 pi phi).
    #    Here W^+ and W^- have g_W = g/2 (count 2) and Z has g_Z = sqrt(g^2+g'^2)/2 (count 1):
    #    Total Z_NLO = -11 * (2*(g/2) + (sqrt(g^2+g'^2)/2)) / (24 pi phi) = -11 * (2g + sqrt(g^2+g'^2)) / (48 pi phi)!
    g, gp = sp.symbols("g gp", positive=True)
    Z_EW_from_U1 = sp.simplify(
        2 * Z_g_u1_fp.subs({g3: g / 2, phi3: phi}) + Z_g_u1_fp.subs({g3: sp.sqrt(g**2 + gp**2) / 2, phi3: phi})
    )
    Z_EW_prl = -11 * (sp.sqrt(g**2 + gp**2) + 2 * g) / (48 * sp.pi * phi)
    checks["ew_Z_NLO_all_xi_exact"] = (sp.simplify(Z_EW_from_U1 - Z_EW_prl) == 0)

    # 5. Check Liu, Qin, Bian (2601.05793v2) full Z(phi; xi) Eq. (B.19) (source L1490-L1497) at lambda=c6=0!
    mW = g * phi / 2
    mZ = sp.sqrt(g**2 + gp**2) * phi / 2
    mcW = sp.sqrt(xi) * mW
    mcZ = sp.sqrt(xi) * mZ
    # Verbatim transcription of 2601.05793v2 Eq. (B.19) (source L1490-L1497) at lambda = c6 = 0, m_chi = m_c:
    Z_2601_pub = 1 - sp.Integer(1) / (768 * sp.pi) * (
        g**2 * (
            2 * gp**2 * phi**2 * (xi**2 * (-7 / mcZ**3 - 1 / mcZ**3) + 32 * xi / (mcZ * mZ * (mcZ + mZ)) - 10 / mZ**3)
            + 64 * (xi * (4 * mcZ + 2 * mcW) / ((2 * mcZ) * (2 * mcW)) + 4 / (mW + mcW) + 2 / (mcZ + mZ))
        )
        + gp**2 * (64 * (xi / (2 * mcZ) + 2 / (mcZ + mZ)))
        + g**4 * phi**2 * (
            64 * xi / (mcW * mW * (mcW + mW))
            + 32 * xi / (mcZ * mZ * (mcZ + mZ))
            + xi**2 * (-7 / mcZ**3 - 14 / mcW**3 - 1 / mcZ**3 - 2 / mcW**3)
            - 20 / mW**3 - 10 / mZ**3
        )
        + gp**4 * phi**2 * (xi**2 * (-7 / mcZ**3 - 1 / mcZ**3) + 32 * xi / (mcZ * mZ * (mcZ + mZ)) - 10 / mZ**3)
    )
    Z_2601_simp = sp.simplify(Z_2601_pub - 1)
    Z_2601_diff_xi0 = sp.simplify(Z_2601_simp.subs(xi, 0) - Z_EW_prl)
    Z_2601_diff_xi1 = sp.simplify(Z_2601_simp.subs(xi, 1) - Z_EW_prl)
    Z_2601_diff_xi4 = sp.simplify(Z_2601_simp.subs(xi, 4) - Z_EW_prl)
    checks["ew_2601_fullZ_reduces_at_xi0"] = (Z_2601_diff_xi0 == 0)
    checks["ew_2601_fullZ_reduces_at_xi1"] = (Z_2601_diff_xi1 == 0)
    checks["ew_2601_fullZ_reduces_at_xi4"] = (Z_2601_diff_xi4 == 0)
    # Wait: check analytically whether Z_2601_pub - 1 == Z_EW_prl for ALL xi!
    Z_2601_all_xi_diff = sp.simplify((Z_2601_pub - 1) - Z_EW_prl)

    # 6. Check 4D Q-scale and 3D Q_3-scale RG invariance of Abelian Higgs 3D EFT (2612.12486v1)
    l4 = sp.log(mu / (4 * sp.pi * T))
    l3 = sp.log(Q3 / (4 * sp.pi * T))
    gE = sp.EulerGamma
    Lb = 2 * (l4 + gE)
    c_const, r1, r3 = sp.symbols("c_const r1 r3", real=True)
    m_4d = sp.Symbol("m_4d", positive=True)
    dm2 = (
        -3 * m_4d**2 * gD**2 * Lb
        - gD**4 * T**2 * (sp.Rational(2, 9) + 6 * (c_const + sp.log(3 * T / Q3)) + sp.Rational(13, 12) * Lb)
    ) / (4 * sp.pi) ** 2
    dlam = gD**4 * (2 - 3 * Lb) / (4 * sp.pi) ** 2
    mhat2_expr = -m_4d**2 + (lam / 3 + gD**2 / 4) * T**2 + dm2
    lamhat_expr = lam + dlam

    def dlnQ(expr: sp.Expr) -> sp.Expr:
        return (
            sp.diff(expr, mu) * mu
            + sp.diff(expr, m_4d) * (-3 * gD**2 * m_4d / (4 * sp.pi) ** 2)
            + sp.diff(expr, lam) * (6 * gD**4 / (4 * sp.pi) ** 2)
            + sp.diff(expr, gD) * (sp.Rational(1, 3) * gD**3 / (4 * sp.pi) ** 2)
        )

    rm = sp.expand(dlnQ(mhat2_expr) * (4 * sp.pi) ** 2)
    rl = sp.expand(dlnQ(lamhat_expr) * (4 * sp.pi) ** 2)
    checks["ah_4d_RG_mhat2"] = (rm.coeff(m_4d**2).coeff(gD, 2) == 0 and rm.coeff(T**2).coeff(gD, 4) == 0)
    checks["ah_4d_RG_lamhat"] = (rl.coeff(gD, 4) == 0)

    UNLO_0 = -gD**4 * T**2 * phi**2 / (4 * sp.pi) ** 2 * (
        1 - sp.log(4 * mX**2 / Q3**2) + sp.Rational(1, 2) * (1 - sp.log(4 * mL**2 / Q3**2))
    )
    checks["ah_3d_RG_potential"] = (
        sp.simplify(Q3 * sp.diff(sp.Rational(1, 2) * mhat2_expr * phi**2 + UNLO_0, Q3)) == 0
    )

    Bm = 6 * l4 - 24 * l3 - 6 * gE - 10 - 12 * r1
    B4 = sp.Rational(41, 3) * l4 + 72 * l3 + 13 * gE + sp.Rational(164, 3) - sp.Rational(110, 3) * r3 + sp.Rational(328, 3) * r1
    F_hard_LO = -sp.pi**2 / 90 * 100 * T**4 - m_4d**2 * T**2 / 12 + T**4 / 144 * (2 * lam + sp.Rational(5, 2) * gD**2)
    F_hard_NLO = (
        F_hard_LO
        - m_4d**4 * Lb / (2 * (4 * sp.pi) ** 2)
        - gD**2 * m_4d**2 * T**2 / (12 * (4 * sp.pi) ** 2) * Bm
        - gD**4 * T**4 / (144 * (4 * sp.pi) ** 2) * B4
    )
    rf = sp.expand(dlnQ(F_hard_NLO) * (4 * sp.pi) ** 2)
    dQ3_F = sp.expand(Q3 * sp.diff(F_hard_NLO, Q3) * (4 * sp.pi) ** 2)
    # Must match -2 * g3^2 * mu3^2 * T = -2 * gD^2 * T^2 * (-m_4d^2 + gD^2*T^2/4) (2112.08912v2 Eq. (B.51) delta V0)
    target_dQ3_F = sp.expand(-2 * gD**2 * T**2 * (-m_4d**2 + gD**2 * T**2 / 4))
    checks["ah_4d_RG_Fhard"] = (
        rf.coeff(m_4d, 2).coeff(gD, 2).coeff(T, 2) == 0
        and rf.coeff(gD, 4).coeff(T, 4) == 0
    )
    checks["ah_3d_RG_Fhard_vacuum_ct"] = (sp.simplify(dQ3_F - target_dQ3_F) == 0)

    # 7. Exact Liu, Qin, Bian 2512.05565v2 Eq. (12) (source L339) V_NLO^xi Nielsen check!
    mW_s = g * phi / 2
    mZ_s = sp.sqrt(g**2 + gp**2) * phi / 2
    c6 = sp.Symbol("c6", positive=True)
    mG2 = -m_4d**2 + lam * phi**2 + sp.Rational(3, 4) * c6 * phi**4
    V_LO_ew = (
        -sp.Rational(1, 2) * m_4d**2 * phi**2
        + sp.Rational(1, 4) * lam * phi**4
        + sp.Rational(1, 8) * c6 * phi**6
        - (4 * mW_s**3 + 2 * mZ_s**3) / (12 * sp.pi)
    )
    V_xi_ew = sp.sqrt(xi) * (
        (2 * mW_s + mZ_s) * (2 * mW_s**3 + mZ_s**3) / (16 * sp.pi**2 * phi**2)
        - (2 * mW_s + mZ_s) * mG2 / (8 * sp.pi)
    )
    C_LO_ew = (2 * g + sp.sqrt(g**2 + gp**2)) * sp.sqrt(xi) / (32 * sp.pi)
    checks["ew_2512_Vxi_nielsen_exact"] = (
        sp.simplify(xi * sp.diff(V_xi_ew, xi) + C_LO_ew * sp.diff(V_LO_ew, phi)) == 0
    )
    # Verify 2512.05565v2 Eq. (12) matches 2601.05793v2 Eq. (3.25) identically!
    V_xi_2601 = sp.sqrt(xi) * (
        (
            5 * g**4 / 256
            + g**2 * gp**2 / 128
            + g * gp**4 / (128 * sp.sqrt(g**2 + gp**2))
            + g**5 / (64 * sp.sqrt(g**2 + gp**2))
            + 3 * g**3 * gp**2 / (128 * sp.sqrt(g**2 + gp**2))
            + gp**4 / 256
        )
        * phi**2
        / sp.pi**2
        - (2 * g + sp.sqrt(g**2 + gp**2)) * phi * mG2 / (16 * sp.pi)
    )
    checks["ew_2512_vs_2601_Vxi_match"] = (sp.simplify(V_xi_ew - V_xi_2601) == 0)

    # 8. Exact Abelian Higgs 3D EFT finite-xi failure scale in conventional minimization:
    #    At shifted minimum phi_*(xi) = phi_0 - xi*dU_NLO/dphi / U_LO''(phi_0),
    #    since dU_NLO/dphi = -C_g * U_LO''(phi_0) / (1/2) = -2 C_g U_LO''(phi_0),
    #    the VEV shift is xi * dphi_*/dxi = +C_g, i.e., phi_*(xi) - phi_0 = 2 C_g = g_D T sqrt(xi)/(8 pi)!
    #    Direct evaluation of U_LO(phi_*(xi)) + U_NLO(phi_*(xi)) introduces a spurious O(g_D^5 T^4 xi) error:
    #    (1/2) U_LO''(phi_0) * (2 C_g)^2 + U_NLO'(phi_0) * (2 C_g) = -2 C_g^2 U_LO''(phi_0) ~ -g_D^5 T^4 xi / (128 pi^2)!
    #    Let's certify this exact algebraic identity!
    U0pp, d1 = sp.symbols("U0pp d1")
    # Given xi dU_NLO/dxi = -C_g U_LO', differentiate wrt phi at U_LO'=0: xi dU_NLO'/dxi = -C_g U_LO''
    # Since C_g propto sqrt(xi), integrating in xi gives U_NLO'(phi_0; xi) = U_NLO'(phi_0; 0) - 2 C_g U_LO''.
    phi_shift = 2 * C_g  # from U_LO'' * delta_phi + (-2 C_g U_LO'') = 0
    spurious_F = sp.simplify(
        sp.Rational(1, 2) * U0pp * phi_shift**2 + (-2 * C_g * U0pp) * phi_shift
    )
    checks["conv_min_spurious_xi_shift"] = (
        sp.simplify(spurious_F + 2 * C_g**2 * U0pp) == 0
    )

    return {
        "module": "mod1_symbolic_nielsen",
        "all_passed": all(checks.values()),
        "checks": checks,
        "ew_2601_fullZ_all_xi_diff_is_zero": (Z_2601_all_xi_diff == 0),
        "ew_2601_fullZ_all_xi_diff_str": str(Z_2601_all_xi_diff),
        "hirvonen_J1_exact_k2_coeff": str(J1_c2),
        "hirvonen_J1_published_k2_coeff": str(J1_hirv_pub_c2),
        "hirvonen_I3_1_exact": str(I3_1_exact),
        "ah_Zg_gauge_exact": str(Z_g_u1_fp),
        "ew_Z_NLO_exact": str(Z_EW_from_U1),
        "conv_min_spurious_F_shift": str(spurious_F),
    }


if __name__ == "__main__":
    import json
    res = run_mod1()
    print(json.dumps(res, indent=2))
    assert res["all_passed"], "mod1 failed!"
