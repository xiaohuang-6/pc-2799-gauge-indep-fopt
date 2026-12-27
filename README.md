# PC-2799: Gauge-Independent Thermodynamics, Nucleation, Timescales, and Bubble-Wall Velocities for Cosmological First-Order Phase Transitions

**Author:** Xiao Huang (Duke University, ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029))  
**Problem:** [PC-002799](https://openrsi.foundation/openrsi-physics/commons/p/PC-002799/) — *Gauge-independent thermodynamic, nucleation, and bubble-wall-velocity predictions for cosmological first-order phase transitions* (`cosmology`, `partially_resolved`)  
**Claim:** `partial result` (zero overlap with open submission `#8445` on the $\mathbb{Z}_2$ real-singlet `xSM` slice; builds on challenge `#8248`)

## Attribution: What Is New vs. Reproduced

### Reproduced from prior work (not new results)
- **R. Ou and M. Zhang, [`arXiv:2612.12486v1`](https://arxiv.org/abs/2612.12486v1) (8 December 2026):**
  - `BP1`/`BP2` benchmark inputs (`Table 2`, $Q = 3783, 162.9\,\mathrm{GeV}$), 3D EFT LO and NLO nucleation observables, and all four full-EOS LTE wall velocities (`Table 3`: `BP1` LO $0.57981$, `BP1` NLO $0.57839$, `BP2` LO $0.58303$, `BP2` NLO $0.57966$).
  - Loss of the conventional one-loop `BP2` stable hybrid wall root at small $\xi$: Ou & Zhang explicitly report in Sec. 4.3 (and Sec. 5.3) that no stable root exists for $\xi < 0.684$.
  - Conventional one-loop Arnold–Espinosa finite-$\xi$ drifts over $\xi \in [0, 20]$ (their Sec. 4.2).
  - The surface-term argument for the gauge independence of $B_1$ (their Sec. 5.2, Eq. (100), $\xi_3 \partial_{\xi_3} B_1 = -\frac{4\pi C_g}{T}[r^2 \phi'_{b,0}]_0^\infty = 0$; building on Löfgren et al., `arXiv:2112.05472v2`, and Hirvonen et al., `arXiv:2112.08912v2`, and generalized to electroweak by Liu, Qin & Bian, `arXiv:2512.05565v2` Eq. (29)).
  - The strict two-loop $\hbar$-expansion Nielsen cancellation and $\mathcal{O}(g_D^4)$ 3D EFT potential Nielsen identity (their Sec. 5.1; following Patel & Ramsey-Musolf, `arXiv:1101.4665v2`).
- **D. Croon et al., `arXiv:2009.10080` Eq. (B.123):** reference $1/\epsilon$ pole used to cross-check our first-principles $d = 3 - 2\epsilon$ calculation.

### New contributions in this submission
1. **First-principles $d = 3 - 2\epsilon$ audit & erratum in `Phys. Rev. D 114, L031703 (2026)` / `arXiv:2512.05565v2` (`src/mod2_smeft_prd_audit.py`):**
   - Computes the ultrasoft 3D $SU(2)_L\times U(1)_Y$-Higgs two-loop potential $V_2(\phi;\xi=0,m_h=m_G=0)$ from scratch in $d=3-2\epsilon$ dimensions (matching Croon et al., `arXiv:2009.10080`, Eq. (B.123) and the pure $U(1)_Y$ doublet limit identically).
   - Proves that the printed $V_{\mathrm{NLO}}^0 = A\phi^2 + B\phi^2\ln(\phi/\bar\mu)$ in `arXiv:2512.05565v2` Eqs. (13)–(15) (`sources[2]` of `PC-2799`; $B$ in Eq. (15)) has wrong $B = (-17 g^4 + 18 g^2 g'^2 + 3 g'^4)/(512\pi^2)$ instead of exact $(-51 g^4 + 18 g^2 g'^2 + 5 g'^4)/(512\pi^2)$ (violating 3D $\overline{\mathrm{MS}}$ RG invariance), a spurious $\ln(m_W + m_Z)$ term in Eq. (14) that cancels identically when $m_G=0$, and the wrong sign at SM couplings $(g,g')=(0.65,0.35)$ certified in 50-dps Arb.
   - Reports the counterfactual shift in bounce action $\mathcal{B}_0 + \mathcal{B}_1$, nucleation rate $e^{-\Delta\mathcal{B}_1}$, $\beta/H$, and $\bar\mu_3 \in [0.5, 2]T_n$ variation **that the printed formula would produce if used in our 3D SMEFT calculation** at $\Lambda = 590, 600, 610\,\mathrm{GeV}$ — **without claiming that `arXiv:2512.05565v2` used that printed expression numerically; the effect on the paper's published numerical results is left undetermined.** Also certifies the zero-crossing $\phi_{Z=0}/\phi_0 \in [0.0411, 0.0493]$ where Eq. (17) diverges, audits text/sign errata in `2512.05565v2` (incl. Supplemental Material) and `2601.05793v2`, and confirms $V_{\mathrm{NLO}}^\xi$ (Eq. (12)), $C_{\mathrm{LO}}$ (Eq. (26)), and $Z_{\mathrm{NLO}}$ (Eq. (8)) are exact.

2. **Symbolic $Z_{\mathrm{NLO}}$ / RG checks, finite-$\xi$ error formula, & master-integral errata (`src/mod1_symbolic_nielsen.py`):**
   - First-principles calculation of the 3D wave-function renormalization $Z_{\mathrm{NLO}}(\phi;\xi)$ for both Abelian Higgs (with $B_0$) and $SU(2)_L\times U(1)_Y$-Higgs (including `arXiv:2601.05793v2` full $R_\xi$ $Z(\phi;\xi)$, Eq. (B.19), at $\lambda = c_6 = 0$), proving exact $\xi$-cancellation at $\mathcal{O}(g)$ for all $\xi$.
   - Exact 4D $Q$-scale and 3D $Q_3$-scale RG invariance checks of the Abelian Higgs 3D EFT matching relations and hard free energy $\mathcal{F}_{\mathrm{hard}}^{\mathrm{NLO}}(T)$.
   - Explicit finite-$\xi$ failure formula for direct minimization: $\delta\mathcal{F}_{\mathrm{spurious}} = -2 C_g^2 U''_{\mathrm{LO}}(\phi_0) \propto -g_D^5 T^4 \xi$.
   - First-principles verification of 3D master integrals $I_1^3(m)$, $J_1(m_1,m_2)$, $I_{SS}$, $I_{VV}$, $I_{VS}^{HH,H\tilde H,\tilde H\tilde H}$, catching published sign errors in Hirvonen et al. (`arXiv:2112.08912v2` Eqs. (B.24) and (B.36), and `arXiv:2601.05793v2` Eq. (C.3)).
   - *(Note: `mod1` also includes symbolic machine-checks reproducing the known two-loop $\hbar$-expansion cancellation, $\mathcal{O}(g_D^4)$ Nielsen identities, and $B_1$ surface-term argument credited above — these are reproductions, not new theorems.)*

3. **Auxiliary Arb certifications & diagnostics on the `BP1`/`BP2` reproductions (`src/mod3_abelian_higgs_eft.py`, `src/mod4_hydro_wall_speed.py`):**
   - Adds 80-dps outward-rounded `python-flint` Arb certifications of the matching constants and phase free-energy gauge invariance ($\max_{\xi_3}|\Delta\mathcal{F}_{\mathrm{NLO}}|/|\Delta U_{\mathrm{LO}}| = 2.502\times 10^{-60}$ for `BP1`, $2.215\times 10^{-62}$ for `BP2`), explicit Yukawa-tail-completed bounce invariance residuals ($\max_{\xi_3}|\Delta\mathcal{B}_1| = 1.742\times 10^{-7}, 1.467\times 10^{-7}$), $Q/Q_0 \in \{0.5, 2.0\}$ and $Q_3/\kappa T \in \{0.5, 0.8, 1.2, 2.0\}$ scale-variation bands (documenting $\beta/H < 0$ at $1.2\kappa T$ and $\mathcal{B}_0 + \mathcal{B}_1 < 0$ at $2.0\kappa T$), large-$\xi$ Arnold–Espinosa ring-term shifted-minimum handling ($\phi_+(T) > 0$), and explicit entropy-slope stability diagnostics $d\mathcal{R}/dv_w < 0$.
   - The underlying `BP1`/`BP2` Table 3 wall speeds, small-$\xi$ `BP2` one-loop root loss ($\xi < 0.684$ in Ou & Zhang, Sec. 4.3), and $B_1$ surface-term argument (Ou & Zhang, Sec. 5.2) are **reproductions** of Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026), not new results.

4. **Bubble-lifetime distribution, Friedmann–JMAK, and timescale validity (`src/mod5_timescales_jmak.py`):**
   - 50-dps Arb evaluation of the closed-form ratio $\beta_\nu/\beta_2 = [6^{1/3}\Gamma(4/3)]^{-1}$ already printed in `arXiv:2608.30115v2` Eq. (5.7) (showing that its trailing `$\approx \beta_2$` remark corresponds to a $>4.27\times$ shift in the cubic scale $(R_*\beta)^3$).
   - Exact normalization defect theorem for incomplete/eternally-inflating transitions.
   - Coupled JMAK/lifetime-distribution sweep tracking the breakdown and sign flip of single-timescale $\beta_1(t_p)$ for minimum-action (Gaussian) nucleation.
   - Line-by-line verification of `arXiv:2608.30115v2` Appendix A errata (Eqs. (A.4), (A.9), (A.10), (A.12), plus Eq. (3.13) and Eq. (5.2)) and confirmation that Eq. (A.17) $\Pi_{A'} = \frac{5}{12} g^2 T^2$ is exact for $Q_L = +\frac{1}{2}, Q_R = -\frac{1}{2}$.

5. **Adversarial Tamper Suite (`src/mod6_tamper_tests.py`):**
   - 16/16 adversarial mutations across all modules and `manifest.json` SHA-256 verification must be rejected.

## Reproduction

```bash
export PYTHONDONTWRITEBYTECODE=1
./verify.sh
```

Requires Python 3.11+ with `python-flint`, `sympy`, `numpy`, and `scipy`. No network access is performed during verification. See [proof.md](proof.md) for full derivations, exact tables, primary-source errata, and scope boundaries, [check_output.txt](check_output.txt) for the pinned verification output, and [log.md](log.md) / [trace/events.jsonl](trace/events.jsonl) for the chronological development record.
