# PC-2799: Gauge-Independent Thermodynamics, Nucleation, Timescales, and Bubble-Wall Velocities for Cosmological First-Order Phase Transitions

**Author:** Xiao Huang (Duke University, ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029))  
**Problem:** [PC-002799](https://openrsi.foundation/openrsi-physics/commons/p/PC-002799/) — *Gauge-independent thermodynamic, nucleation, and bubble-wall-velocity predictions for cosmological first-order phase transitions* (`cosmology`, `partially_resolved`)  
**Claim:** `partial result` (zero overlap with open submission `#8445` on the $\mathbb{Z}_2$ real-singlet `xSM` slice; builds on challenge `#8248`)

## Summary of Contributions

1. **Exact Analytic Proofs & Symbolic Certification (`src/mod1_symbolic_nielsen.py`):**
   - Strict two-loop $\hbar$-expansion Nielsen cancellation for phase free energies $\mathcal{F}_\pm(T)$ and temperature derivatives.
   - Strict $\mathcal{O}(g_D^4)$ 3D EFT Nielsen identities for $U_{\mathrm{NLO}}$, $Z_g$, and the bounce-action surface term $\xi_3 \partial_{\xi_3} \mathcal{B}_1 = -\frac{4\pi C_g}{T}[r^2 \phi'_{b,0}]_0^\infty = 0$.
   - First-principles calculation of the 3D wave-function renormalization $Z_{\mathrm{NLO}}(\phi;\xi)$ for both Abelian Higgs (with $B_0$) and $SU(2)_L\times U(1)_Y$-Higgs, proving exact $\xi$-cancellation at $\mathcal{O}(g)$ for all $\xi$.
   - Exact 4D $Q$-scale and 3D $Q_3$-scale RG invariance checks of the Abelian Higgs 3D EFT matching relations and hard free energy $\mathcal{F}_{\mathrm{hard}}^{\mathrm{NLO}}(T)$.
   - Exact finite-$\xi$ failure formula for direct minimization: $\delta\mathcal{F}_{\mathrm{spurious}} = -2 C_g^2 U''_{\mathrm{LO}}(\phi_0) \propto -g_D^5 T^4 \xi$.
   - First-principles verification of 3D master integrals $I_1^3(m)$, $J_1(m_1,m_2)$, $I_{SS}$, $I_{VV}$, $I_{VS}^{HH,H\tilde H,\tilde H\tilde H}$, catching published sign errors in Hirvonen et al. (`arXiv:2112.08912v2`).

2. **First-Principles 3D Dim-Reg Audit of `Phys. Rev. D 114, L031703 (2026)` / `arXiv:2512.05565v2` (`src/mod2_smeft_prd_audit.py`):**
   - Computes the ultrasoft 3D $SU(2)_L\times U(1)_Y$-Higgs two-loop potential $V_2(\phi;\xi=0,m_h=m_G=0)$ from scratch in $d=3-2\epsilon$ dimensions (matching the exact $1/\epsilon$ pole of Croon et al., `arXiv:2009.10080v2`, Eq. (C.18) identically).
   - Proves that the published $V_{\mathrm{NLO}}^0 = A\phi^2 + B\phi^2\ln(\phi/\bar\mu)$ in `arXiv:2512.05565v2` (literally `sources[2]` of `PC-2799`) has wrong $B = (-17 g^4 + 18 g^2 g'^2 + 3 g'^4)/(512\pi^2)$ instead of exact $(-51 g^4 + 18 g^2 g'^2 + 5 g'^4)/(512\pi^2)$ (violating 3D $\overline{\mathrm{MS}}$ RG invariance), a spurious $\ln(m_W + m_Z)$ term that cancels identically when $m_G=0$, and the wrong sign at SM couplings $(g,g')=(0.65,0.35)$.
   - Quantifies the numerical shift on the 3D SMEFT bounce action $\mathcal{B}_0 + \mathcal{B}_1$, nucleation temperature $T_n$, $\beta/H$, and spurious $\bar\mu_3$ variation at $\Lambda = 570, 590, 600\,\mathrm{GeV}$, plus the breakdown of the Eq. (380) bounce approximation where $Z(\phi)$ crosses zero.

3. **Dark-Sector $U(1)_D$ Abelian Higgs 3D EFT & Finite-$\xi$ Replication (`src/mod3_abelian_higgs_eft.py`):**
   - Independent reproduction and `python-flint` Arb certification of `BP1` and `BP2` from Ou & Zhang (`arXiv:2612.12486v1`, Dec 2026) Table II and Table III, plus $Q$ and $Q_3$ scale-variation truncation uncertainty bands and conventional one-loop Arnold–Espinosa $\xi \in [0, 20]$ scans.

4. **Full-EOS Relativistic Bubble-Wall Velocity & Landau-Gauge Breakdown (`src/mod4_hydro_wall_speed.py`):**
   - Exact Rankine–Hugoniot wall/shock matching, self-similar fluid ODEs with temperature-dependent $c_{s,\pm}^2(T)$, full-EOS Jouguet velocity $v_J$, entropy residual $\mathcal{R}(v_w)=0$, and quasistatic stability test $P'_{\mathrm{net}}(v_*)<0$.
   - Independently reproduces `BP1`/`BP2` LO and NLO wall speeds and demonstrates the qualitative Landau-gauge ($\xi=0$) artifact on `BP2` where the conventional one-loop calculation loses its stable hybrid wall root while $\xi \ge 1$ and both gauge-independent 3D EFT orders retain a stable hybrid wall.

5. **Bubble-Lifetime Distribution, Friedmann–JMAK, and Timescale Validity (`src/mod5_timescales_jmak.py`):**
   - Arb-certified ratio $\beta_\nu/\beta_2 = [6^{1/3}\Gamma(4/3)]^{-1}$ (showing a $>4.27\times$ cubic shift relative to $\beta_2$, refining `arXiv:2608.30115v2`).
   - Exact normalization defect theorem for incomplete/eternally-inflating transitions.
   - Coupled JMAK/lifetime-distribution sweep tracking the breakdown and sign flip of single-timescale $\beta_1(t_p)$ for minimum-action (Gaussian) nucleation.
   - Line-by-line verification of `arXiv:2608.30115v2` Appendix A errata (and confirmation that $\Pi_{A'} = \frac{5}{12} g^2 T^2$ is exact for $Q_L = +\frac{1}{2}, Q_R = -\frac{1}{2}$).

6. **Adversarial Tamper Suite (`src/mod6_tamper_tests.py`):**
   - 16/16 adversarial mutations across all modules and `manifest.json` SHA-256 verification must be rejected.

## Reproduction

```bash
export PYTHONDONTWRITEBYTECODE=1
./verify.sh
```

Requires Python 3.11+ with `python-flint`, `sympy`, `numpy`, and `scipy`. No network access is performed during verification. See [proof.md](proof.md) for full derivations, exact tables, primary-source errata, and scope boundaries, [check_output.txt](check_output.txt) for the pinned verification output, and [log.md](log.md) / [trace/events.jsonl](trace/events.jsonl) for the chronological development record.
