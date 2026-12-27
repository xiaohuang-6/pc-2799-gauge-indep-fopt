"""Master certification driver for PC-2799 gauge-independent FOPT verification suite."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mod1_symbolic_nielsen import run_mod1
from src.mod2_smeft_prd_audit import run_mod2
from src.mod3_abelian_higgs_eft import run_mod3
from src.mod4_hydro_wall_speed import run_mod4
from src.mod5_timescales_jmak import run_mod5
from src.mod6_tamper_tests import run_mod6


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(val: float, fmt: str = ".6f") -> str:
    return "NONE" if val is None else format(val, fmt)


def main() -> int:
    write_outputs = "--write" in sys.argv
    m1 = run_mod1()
    m2 = run_mod2()
    m3 = run_mod3()
    m4 = run_mod4()
    m5 = run_mod5()

    summary = {
        "problem_id": "PC-002799",
        "title": "Gauge-independent thermodynamic, nucleation, and bubble-wall-velocity predictions for cosmological first-order phase transitions",
        "attribution_and_scope": {
            "reproductions_credited_to_ou_zhang_2612_12486v1": {
                "reference": "R. Ou and M. Zhang, arXiv:2612.12486v1 (8 December 2026)",
                "items": [
                    "BP1/BP2 3D EFT LO and NLO nucleation parameters and full-EOS LTE wall velocities (their Table 3, tab:VI_gi_values; inputs Table 2, tab:IV_parameters)",
                    "Loss of the conventional one-loop BP2 stable stationary wall root at small xi (their Sec. 4.3 reports no stable root for xi < 0.684; checked here at xi = 0.0, 0.5 absent vs 1.0, 20.0 present)",
                    "Surface-term argument for the gauge independence of B_1 (their Sec. 5.2, Eq. (100); building on Lofgren et al. arXiv:2112.05472v2 and Hirvonen et al. arXiv:2112.08912v2, generalized to EW by Liu, Qin & Bian arXiv:2512.05565v2 Eq. (29))",
                    "Strict two-loop hbar-expansion Nielsen cancellation and O(g_D^4) potential Nielsen identity (their Sec. 5.1; following Patel & Ramsey-Musolf arXiv:1101.4665v2)",
                    "Conventional one-loop Arnold-Espinosa finite-xi drifts over xi in [0, 20] (their Sec. 4.2)",
                ],
            },
            "new_contributions_in_this_submission": [
                "First-principles d=3-2*eps derivation of ultrasoft SU(2)_L x U(1)_Y-Higgs V_2(phi; xi=0, m_h=m_G=0) establishing the PRD 114, L031703 (2026) / arXiv:2512.05565v2 Eqs. (13)-(15) erratum (wrong B in Eq. (15), RG violation, spurious ln(m_W+m_Z) in Eq. (14), SM sign flip in Arb), plus phi_{Z=0}/phi_0 crossing where Eq. (17) diverges and additional errata/confirmations in 2512.05565v2 (incl. SM) and 2601.05793v2",
                "First-principles 3D Z_NLO(phi; xi) xi-cancellation checks (including 2601.05793v2 full Z, Eq. (B.19), at lambda=c_6=0), 4D/3D RG checks, explicit finite-xi direct-minimization error formula -2 C_g^2 U_LO''(phi_0), and two master-integral sign errata in Hirvonen et al. (arXiv:2112.08912v2 Eqs. (B.24) and (B.36))",
                "Auxiliary 80-dps Arb gauge-invariance certifications, explicit Yukawa-tail boundary residuals, Q/Q_3 scale-variation bands (including Q_3=1.2, 2.0 kappa*T breakdowns), large-xi shifted-minimum diagnostics, and dR/dv_w stability slopes on the BP1/BP2 reproductions",
                "50-dps Arb evaluation of the closed-form beta_nu/beta_2 ratio printed in arXiv:2608.30115v2 Eq. (5.7) (quantifying the >4.27x cubic factor behind the trailing '~ beta_2' remark), normalization-defect theorem for incomplete transitions, Gaussian minimum-action beta_1(t_p) sign-flip sweep, and Appendix A errata audit of arXiv:2608.30115v2 (Eqs. (A.4), (A.9), (A.10), (A.12); Eq. (A.17) exact)",
                "Deterministic 16-case adversarial tamper suite and SHA-256 manifest verification",
            ],
            "scoping_of_2512_05565v2_smeft_shifts": (
                "The bounce-action (delta_B1), nucleation-rate (exp(-delta_B1)), beta/H, and mu_bar_3-variation shifts "
                "reported in mod2.smeft_bounce_impact represent the counterfactual effect that the printed V_NLO^0 formula "
                "(arXiv:2512.05565v2 Eqs. (13)-(15), with B in Eq. (15)) would have if inserted into our own 3D SMEFT calculation; they do "
                "NOT prove that arXiv:2512.05565v2 used that printed expression numerically (the paper gives only plotted "
                "curves without tabulated values or public code). The effect on the paper's published numerical results is "
                "left undetermined."
            ),
        },
        "all_physics_passed": all([m1["all_passed"], m2["all_passed"], m3["all_passed"], m4["all_passed"], m5["all_passed"]]),
        "mod1": m1,
        "mod2": m2,
        "mod3": m3,
        "mod4": m4,
        "mod5": m5,
    }

    sub_dir = REPO_ROOT / "submission"
    summary_path = sub_dir / "summary.json"
    manifest_path = sub_dir / "manifest.json"
    if write_outputs:
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        tracked = [
            "src/__init__.py",
            "src/mod1_symbolic_nielsen.py",
            "src/mod2_smeft_prd_audit.py",
            "src/mod3_abelian_higgs_eft.py",
            "src/mod4_hydro_wall_speed.py",
            "src/mod5_timescales_jmak.py",
            "src/mod6_tamper_tests.py",
            "submission/certify_all.py",
            "submission/summary.json",
        ]
        manifest = {
            "problem_id": "PC-002799",
            "files": {rel: _sha256(REPO_ROOT / rel) for rel in tracked},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    else:
        # Strict verification against pinned manifest & summary!
        if not manifest_path.exists() or not summary_path.exists():
            raise SystemExit("ERROR: missing submission/manifest.json or submission/summary.json")
        manifest = json.loads(manifest_path.read_text())
        for rel, expected in sorted(manifest["files"].items()):
            p = REPO_ROOT / rel
            if not p.exists():
                raise SystemExit(f"ERROR: missing manifest file {rel}")
            actual = _sha256(p)
            if actual != expected:
                raise SystemExit(f"ERROR: sha256 mismatch on {rel}")
        # Verify computed summary matches pinned summary byte-identically (deterministic!)
        computed_txt = json.dumps(summary, indent=2, sort_keys=True) + "\n"
        pinned_txt = summary_path.read_text()
        if computed_txt != pinned_txt:
            raise SystemExit("ERROR: recomputed summary.json differs from pinned summary.json")

    m6 = run_mod6(REPO_ROOT, summary_cache=summary)

    # Canonical deterministic output (NO timestamps, NO local paths!)
    print("PC-2799 DIRECT-PHYSICS CERTIFICATION REPORT")
    print("=" * 64)
    print(f"MOD1_SYMBOLIC_NIELSEN={m1['all_passed']} ({sum(m1['checks'].values())}/{len(m1['checks'])})")
    print(f"  hirvonen_I3_1_exact={m1['hirvonen_I3_1_exact']}")
    print(f"  hirvonen_J1_exact_k2={m1['hirvonen_J1_exact_k2_coeff']} (pub: {m1['hirvonen_J1_published_k2_coeff']})")
    print(f"  ew_2601_fullZ_all_xi_diff_is_zero={m1['ew_2601_fullZ_all_xi_diff_is_zero']}")
    print(f"MOD2_SMEFT_PRD_AUDIT={m2['all_passed']} ({sum(m2['checks'].values())}/{len(m2['checks'])})")
    s2 = m2["symbolic"]
    print(f"  exact_pole_128={s2['pole_128']}")
    print(f"  B_exact_512={s2['B_exact_512']}")
    print(f"  B_prd_512={s2['B_prd_512']}")
    print(f"  RG_violation_512={s2['RG_violation_512']}")
    print(f"  exact_ln_mW_plus_mZ={s2['exact_ln_mW_plus_mZ_coeff']}")
    print(f"  prd_spurious_ln_mW_plus_mZ={s2['prd_spurious_ln_mW_plus_mZ_coeff']}")
    sm = m2["arb_sm_g065_gp035_norm16pi2"]
    print(f"  SM_g0.65_gp0.35_V2_norm16pi2_exact={sm['exact']}")
    print(f"  SM_g0.65_gp0.35_V2_norm16pi2_prd={sm['prd_2026']}")
    print("  [counterfactual: effect IF printed 2512.05565v2 V_NLO^0 were used in our SMEFT calc; paper's published results undetermined]")
    for row in m2["smeft_bounce_impact"]:
        print(
            f"  SMEFT_IF_PRINTED Lambda={row['Lambda']:.0f} GeV: Tn={row['T_n_GeV']:.3f} "
            f"B0={row['B0']:.4f} B1_exact={row['B1_V_exact']+row['B1_Z']:.4f} "
            f"B1_prd={row['B1_V_prd']+row['B1_Z']:.4f} dB1={row['delta_B1_prd_minus_exact']:.4f} "
            f"dmu_exact={row['mu3_spread_exact_0p5_to_2']:.4f} dmu_prd={row['mu3_spread_prd_0p5_to_2']:.4f} "
            f"phiZ0/phi0={row['phi_Z0_over_phi0']:.4f}"
        )
    print(f"MOD3_ABELIAN_HIGGS_EFT={m3['all_passed']} ({sum(m3['checks'].values())}/{len(m3['checks'])})")
    for name in ["BP1", "BP2"]:
        b = m3["benchmarks"][name]
        lo, nlo = b["eft_LO"], b["eft_NLO"]
        rel = b["conv_1loop_rel_change_0_to_20"]
        print(
            f"  {name}: Q={b['Q_GeV']:.3f} kappa={b['kappa']:.6f} "
            f"LO(Tn={lo['T_N']:.4f}, 1e4a={lo['alpha_N_1e4']:.4f}, Psi={lo['Psi_N']:.6f}, bH={lo['beta_H']:.2f}) "
            f"NLO(Tn={nlo['T_N']:.4f}, 1e4a={nlo['alpha_N_1e4']:.4f}, Psi={nlo['Psi_N']:.6f}, bH={nlo['beta_H']:.2f})"
        )
        print(
            f"  {name}_GI: max_rel_dF_NLO={b['arb_F_NLO_gauge_invariance']['max_rel_dF_NLO_over_dU_LO']:.3e} "
            f"max_abs_dB1={b['max_abs_dB1_xi_0_20']:.3e} max_surf={b['max_boundary_surface_term']:.3e}"
        )
        print(
            f"  {name}_CONV1L_0_to_20: dTN={rel['T_N']*100:+.3f}% daN={rel['alpha_N']*100:+.3f}% ddp={rel['dp_over_p']*100:+.3f}%"
        )
    print(f"MOD4_HYDRO_WALL_SPEED={m4['all_passed']} ({sum(m4['checks'].values())}/{len(m4['checks'])})")
    print("  [reproduction of Ou & Zhang arXiv:2612.12486v1 (8 Dec 2026), Table 3 and Sec. 4.3 (no stable BP2 1-loop root for xi<0.684)]")
    for name in ["BP1", "BP2"]:
        for order in ["LO", "NLO"]:
            e = m4["eft_benchmarks"][name][order]
            print(
                f"  {name}_{order}: v_w={_fmt(e['v_w_full_eos'], '.5f')} (pub={e['v_w_pub']:.5f}) "
                f"v_J={e['v_J_full_eos']:.5f} fit={e['two_param_fit']['v_w_fit']:.5f}"
            )
    for xi_s in ["0.0", "0.5", "1.0", "20.0"]:
        r = m4["bp2_conv_1loop_vw_vs_xi"][xi_s]
        print(f"  BP2_CONV1L_xi={xi_s}: v_w={_fmt(r['v_w_full_eos'], '.5f')} v_J={r['v_J']:.5f} fit={r['v_w_fit']:.5f}")
    print(f"MOD5_TIMESCALES_JMAK={m5['all_passed']} ({sum(m5['checks'].values())}/{len(m5['checks'])})")
    print(f"  beta_nu_over_beta_2={m5['arb_ratio']['beta_nu_over_beta_2']}")
    print(f"  cube_gw_scale_factor={m5['arb_ratio']['cube_gw_scale_factor']}")
    print(f"  exp_beta_nu={m5['exponential_case']['beta_nu']:.5f} norm={m5['exponential_case']['norm_nu']:.5f}")
    print(
        f"  incomplete: h_inf={m5['incomplete_case']['h_inf']:.5f} norm={m5['incomplete_case']['norm_nu']:.5f} "
        f"exact_1_minus_defect={m5['incomplete_case']['one_minus_defect_exact']:.5f}"
    )
    print(
        f"  simultaneous: ratio={m5['simultaneous_limit']['ratio_beta_nu_over_beta_sim']:.5f} "
        f"exact={m5['simultaneous_limit']['exact_arb_ratio']:.5f}"
    )
    print(f"TAMPER_TESTS_REJECTED={m6['rejected']}/{m6['total']}")
    for d in m6["details"]:
        print(f"  {d['name']}={'REJECTED' if d['rejected'] else 'LEAKED'}")
    all_ok = summary["all_physics_passed"] and m6["all_passed"]
    print(f"OVERALL_STATUS={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
