# PC-2799: Primary-Source Audit of `PRD 114, L031703 (2026)`, 3D Wave-Function & Master-Integral Audits, JMAK Timescales, and Reproduced `arXiv:2612.12486v1` Wall Velocities

**Problem:** [PC-002799](https://openrsi.foundation/openrsi-physics/commons/p/PC-002799/) — *Gauge-independent thermodynamic, nucleation, and bubble-wall-velocity predictions for cosmological first-order phase transitions* (`cosmology`, `partially_resolved`)  
**Author:** Xiao Huang (Duke University, ORCID: [0000-0002-8680-7029](https://orcid.org/0000-0002-8680-7029))  
**Scope:** Strictly labeled **partial result** complementing open submission `#8445` (which treats the $\mathbb{Z}_2$ real-singlet `xSM` slice with Landau-gauge determinants only) and building on upheld challenge `#8248` (`arXiv:2512.05565v2`).

---

## 1. Executive Summary: What Is New vs. Reproduced

### 1.1 Reproduced from prior work (not new results)
- **R. Ou and M. Zhang, [`arXiv:2612.12486v1`](https://arxiv.org/abs/2612.12486v1) (8 December 2026):**
  - The `BP1` and `BP2` benchmark inputs (`Table 2`), 3D EFT LO/NLO nucleation observables, and all four full-EOS LTE wall velocities (`Table 3`: `BP1` LO `0.57981`, `BP1` NLO `0.57839`, `BP2` LO `0.58303`, `BP2` NLO `0.57966`).
  - The loss of the conventional one-loop `BP2` stable hybrid wall root at small $\xi$: Ou & Zhang explicitly report in Sec. 4.3 (and Sec. 5.3) that no stable $v_w$ exists for $\xi < 0.684$.
  - The conventional one-loop Arnold–Espinosa finite-$\xi$ drifts over $\xi \in [0, 20]$ (their Sec. 4.2).
  - The surface-term argument for the gauge independence of $\mathcal{B}_1$ (their Sec. 5.2, Eq. (100), $\xi_3\partial_{\xi_3}\mathcal{B}_1 = -\frac{4\pi C_g}{T}[r^2\phi'_{b,0}]_0^\infty = 0$; building on Löfgren et al., `arXiv:2112.05472v2`, and Hirvonen et al., `arXiv:2112.08912v2`, and generalized to electroweak by Liu, Qin & Bian, `arXiv:2512.05565v2` Eq. (29)).
  - The strict two-loop $\hbar$-expansion Nielsen cancellation for $\mathcal{F}_\pm(T)$ and the $\mathcal{O}(g_D^4)$ 3D EFT potential Nielsen identity $\xi_3\partial_{\xi_3} U_{\mathrm{NLO}} = -C_g U_{\mathrm{LO},\phi}$ (their Sec. 5.1; following Patel & Ramsey-Musolf, `arXiv:1101.4665v2`).
- **D. Croon et al., `arXiv:2009.10080` (Eq. (B.123)):** reference $1/\epsilon$ pole used to verify our first-principles $d = 3 - 2\epsilon$ calculation.

### 1.2 New contributions in this submission

1. **Substantive erratum in `Phys. Rev. D 114, L031703 (2026)` / `arXiv:2512.05565v2` (`src/mod2_smeft_prd_audit.py`):**
   - Computing the ultrasoft 3D $SU(2)_L\times U(1)_Y$-Higgs two-loop potential $V_2(\phi;\xi=0,m_h=m_G=0)$ from first principles in $d = 3 - 2\epsilon$ dimensions reproduces the exact $1/\epsilon$ pole and $\overline{\mathrm{MS}}$ mass counterterm of Croon et al. (`arXiv:2009.10080`, Eq. (B.123)) identically:
     $$\left.V_2^{\mathrm{exact}}\right|_{1/\epsilon} = \frac{\phi^2}{128(4\pi)^2\epsilon}\left(51 g^4 - 18 g^2 g'^2 - 5 g'^4\right).$$
   - Consequently, the exact logarithmic coefficient of $\phi^2 \ln(\phi/\bar\mu)$ is
     $$B_{\mathrm{exact}} = \frac{-51 g^4 + 18 g^2 g'^2 + 5 g'^4}{512\pi^2},$$
     whereas `arXiv:2512.05565v2` Eq. (15) (source L359–L361) prints
     $$B_{\mathrm{PRD}} = \frac{-17 g^4 + 18 g^2 g'^2 + 3 g'^4}{512\pi^2}.$$
     The published $g^4$ term is off by a factor of $3$ (`-17` vs `-51`) and the $g'^4$ term is off by $40\%$ (`+3` vs `+5`), violating 3D $\overline{\mathrm{MS}}$ RG invariance at $\mathcal{O}(g^4\phi^2)$ by $\frac{34 g^4 - 2 g'^4}{512\pi^2}\phi^2$.
   - The finite part $A_{\mathrm{PRD}}$ (Eq. (14), source L349–L357) carries a spurious $\ln(m_W + m_Z)$ term proportional to $(R^2-1)^2(2R^4+15R^2+3)/R^4$ (with $R \equiv m_Z/m_W = c_W^{-1}$), which cancels identically between the `VVS` and `VVV` sunsets at $m_G = 0$, together with incorrect $\ln(2m_W+m_Z)$, $\ln(m_Z)$, $\ln(2)$, and rational terms. At SM couplings $(g,g') = (0.65, 0.35)$ and $\bar\mu = \phi$, even the sign of $V_{\mathrm{NLO}}^0$ flips (`16\pi^2 V_2^{\mathrm{exact}} = [-0.12058547173468737237 \pm 2.06\times 10^{-21}]` vs `16\pi^2 V_2^{\mathrm{PRD}} = [+0.14271353218105624997 \pm 7.33\times 10^{-22}]`).
   - We also report the counterfactual shift in $\mathcal{B}_1$, $e^{-\Delta\mathcal{B}_1}$, $\beta/H$, and $\bar\mu_3 \in [0.5, 2]T_n$ variation **that the printed formula would produce if inserted into our 3D SMEFT calculation** at $\Lambda = 590, 600, 610\,\mathrm{GeV}$, plus the zero-crossing $\phi_{Z=0}/\phi_0 \in [0.0411, 0.0493]$ where Eq. (17) diverges. This does **not** prove that `arXiv:2512.05565v2` used the printed formula numerically; the effect on the paper's published numerical results is left undetermined.
   - Meanwhile, $V_{\mathrm{NLO}}^\xi$ (Eq. (12)), $C_{\mathrm{LO}}$ (Eq. (26)), and $Z_{\mathrm{NLO}}$ (Eq. (8)) in `arXiv:2512.05565v2`—and the full $R_\xi$ expression for $Z(\phi;\xi)$ at $\lambda = c_6 = 0$ in `arXiv:2601.05793v2` (Eq. (B.19), source L1490–L1497)—are verified **exact**.

2. **3D wave-function derivation, RG checks, finite-$\xi$ error formula, & master-integral errata (`src/mod1_symbolic_nielsen.py`):**
   - First-principles calculation of $Z_{\mathrm{NLO}}(\phi;\xi)$ for both the 3D Abelian Higgs model (including $B_0$) and $SU(2)_L\times U(1)_Y$-Higgs, proving exact cancellation of all $\xi$-dependence at $\mathcal{O}(g)$.
   - Exact 4D $Q$-scale and 3D $Q_3$-scale RG invariance checks of the Abelian Higgs 3D EFT matching relations ($\hat m^2$, $\hat\lambda$, $\mathcal{F}_{\mathrm{hard}}^{\mathrm{NLO}}$).
   - Explicit finite-$\xi$ failure formula for conventional direct minimization: $\delta\mathcal{F}_{\mathrm{spurious}} = -2 C_g^2 U''_{\mathrm{LO}}(\phi_0) = -\frac{g_D^2 T^2 \xi_3}{128\pi^2} U''_{\mathrm{LO}}(\phi_0) = \mathcal{O}(g_D^5 T^4 \xi_3)$.
   - Exact verification of 3D master integrals, catching two sign errors in Hirvonen et al. (`arXiv:2112.08912v2`).

3. **Auxiliary Arb certifications & diagnostics on the `BP1`/`BP2` reproductions (`src/mod3_abelian_higgs_eft.py`, `src/mod4_hydro_wall_speed.py`):**
   - Adds 80-dps `python-flint` Arb certifications of the matching constants and phase free-energy gauge invariance, explicit Yukawa-tail-completed bounce residuals, $Q$ and $Q_3$ scale-variation bands (including the perturbative breakdowns at $Q_3 = 1.2\kappa T$ and $2.0\kappa T$), large-$\xi$ Arnold–Espinosa ring-term shifted-minimum diagnostics ($\phi_+(T) > 0$), and explicit entropy-slope stability values $d\mathcal{R}/dv_w < 0$.
   - The `BP1`/`BP2` Table 3 wall speeds, the small-$\xi$ loss of the conventional one-loop `BP2` wall root ($\xi < 0.684$ in Ou & Zhang, Sec. 4.3), and the $\mathcal{B}_1$ surface-term argument (Ou & Zhang, Sec. 5.2) are **reproductions** of Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026), not new results.

4. **Bubble-lifetime distribution & timescale validity (`src/mod5_timescales_jmak.py`):**
   - 50-dps Arb evaluation of $\beta_\nu/\beta_2 = [6^{1/3}\Gamma(4/3)]^{-1}$ (already given in closed form in `arXiv:2608.30115v2` Eq. (5.7), source L357) and the cubic scale ratio $(\beta_2/\beta_\nu)^3 = 6[\Gamma(4/3)]^3$ (quantifying the trailing `$\approx \beta_2$` remark in Eq. (5.7)).
   - Exact normalization-defect theorem for incomplete transitions ($h(\infty)>0$) and coupled JMAK sweep across exponential, hybrid, Gaussian, and simultaneous regimes documenting the sign flip $\beta_1(t_p) < 0$.
   - Line-by-line verification of `arXiv:2608.30115v2` Appendix A errata (Eqs. (A.4), (A.9), (A.10), (A.12), plus Eqs. (3.13) and (5.2)) and confirmation that Eq. (A.17) $\Pi_{A'} = \frac{5}{12} g^2 T^2$ is exact for $Q_\Phi = 1$, $Q_L = +\frac{1}{2}$, $Q_R = -\frac{1}{2}$.

---

## 2. Exact Nielsen-Identity & Wave-Function Theorems

### 2.1 Strict two-loop $\hbar$-expansion cancellation *(reproduction / symbolic check)*

*(Machine-check reproducing the known derivation in Patel & Ramsey-Musolf, `arXiv:1101.4665v2`, and Ou & Zhang, `arXiv:2612.12486v1`, 8 December 2026, Sec. 5.1; not a new theorem.)*

Expanding $V_{\mathrm{eff}}(\phi,T;\xi) = V_0(\phi) + \hbar V_1(\phi,T;\xi) + \hbar^2 V_2(\phi,T;\xi) + \mathcal{O}(\hbar^3)$, $C = \hbar C_1 + \hbar^2 C_2 + \mathcal{O}(\hbar^3)$, and the phase minimum $\phi_\star = \phi_0 + \hbar\phi_1 + \hbar^2\phi_2 + \mathcal{O}(\hbar^3)$ about a $\xi$-independent tree-level extremum $V_0'(\phi_0)=0$ yields $\phi_1 = -V_1'(\phi_0)/V_0''(\phi_0)$ and
$$\mathcal{F}_\pm(T) = V_0(\phi_0) + \hbar V_1(\phi_0) + \hbar^2\left[V_2(\phi_0) - \frac{(V_1'(\phi_0))^2}{2 V_0''(\phi_0)}\right] + \mathcal{O}(\hbar^3).$$
The $\mathcal{O}(\hbar)$ and $\mathcal{O}(\hbar^2)$ Nielsen identities $\xi\partial_\xi V_1 = -C_1 V_0'$ and $\xi\partial_\xi V_2 = -C_1 V_1' - C_2 V_0'$ imply $\xi\partial_\xi V_1'(\phi_0) = -C_1(\phi_0)V_0''(\phi_0)$ and therefore
$$\xi\partial_\xi\left[V_2(\phi_0) - \frac{(V_1'(\phi_0))^2}{2 V_0''(\phi_0)}\right] = -C_1(\phi_0)V_1'(\phi_0) + C_1(\phi_0)V_1'(\phi_0) = 0.$$
This is checked symbolically in `src/mod1_symbolic_nielsen.py` (`hbar_2loop_F_form`, `hbar_2loop_nielsen_cancel`).

### 2.2 Thermal 3D EFT $\mathcal{O}(g_D^4)$ Nielsen identities, surface-term argument *(reproduction)*, & finite-$\xi$ failure

*(The $\mathcal{O}(g_D^4)$ potential/kinetic Nielsen identities and the surface-term argument for the gauge independence of $\mathcal{B}_1$ are **reproductions** of Ou & Zhang, `arXiv:2612.12486v1`, 8 December 2026, Secs. 5.1–5.2, Eq. (100), building on Löfgren et al., `arXiv:2112.05472v2`, and Hirvonen et al., `arXiv:2112.08912v2`, and generalized to electroweak by Liu, Qin & Bian, `arXiv:2512.05565v2` Eq. (29). What is added here is the explicit finite-$\xi$ direct-minimization error formula $\delta\mathcal{F}_{\mathrm{spurious}}$ below.)*

In the dimensionally reduced Abelian Higgs model with $\lambda \sim g_D^3$, $\phi \sim T$, $\nabla \sim g_D^{3/2}T$, the leading potential $U_{\mathrm{LO}}(\phi,T)$ is manifestly $\xi_3$-independent, while $U_{\mathrm{NLO}}(\phi,T;\xi_3)$ and $Z_g(\phi,T)$ satisfy
$$\xi_3 \partial_{\xi_3} U_{\mathrm{NLO}} = -C_g\,\partial_\phi U_{\mathrm{LO}}, \qquad \xi_3 \partial_{\xi_3} Z_g = -2\,\partial_\phi C_g = 0, \qquad C_g = \frac{g_D T \sqrt{\xi_3}}{16\pi}.$$
On the LO $O(3)$ bounce $\nabla^2\phi_{b,0} = \partial_\phi U_{\mathrm{LO}}(\phi_{b,0},T)$ with $\phi'_{b,0}(0)=0$ and $\phi_{b,0}(r) \propto e^{-m_f r}/r$ as $r\to\infty$, the surface-term argument (Ou & Zhang, `arXiv:2612.12486v1`, Sec. 5.2) gives
$$\xi_3\partial_{\xi_3}\mathcal{B}_1 = -\frac{C_g}{T}\int d^3x\,\nabla^2\phi_{b,0} = -\frac{4\pi C_g}{T}\left[r^2\phi'_{b,0}(r)\right]_0^\infty = 0.$$
Conversely, if one naively minimizes $U_{\mathrm{LO}} + U_{\mathrm{NLO}}$ directly at finite $\xi_3$, the shifted minimum satisfies $\phi_\star(\xi_3) - \phi_0 \simeq 2 C_g = \frac{g_D T\sqrt{\xi_3}}{8\pi}$, inducing a spurious free-energy shift
$$\delta\mathcal{F}_{\mathrm{spurious}} = \frac{1}{2}U''_{\mathrm{LO}}(\phi_0)(2 C_g)^2 + (-2 C_g U''_{\mathrm{LO}}(\phi_0))(2 C_g) = -2 C_g^2 U''_{\mathrm{LO}}(\phi_0) = -\frac{g_D^2 T^2 \xi_3}{128\pi^2} U''_{\mathrm{LO}}(\phi_0).$$
Since $U''_{\mathrm{LO}}(\phi_0) \sim g_D^3 T^2$, the error scales as $\mathcal{O}(g_D^5 T^4 \xi_3)$—explaining quantitatively why conventional minimization remains accurate near $\xi = 0$ yet drifts linearly in $\xi$ (for $\sqrt{\xi}\ll 1/g_D$) and can create or erase hydrodynamic wall roots.

### 2.3 Exact $\xi$-cancellation in $Z_{\mathrm{NLO}}(\phi;\xi)$

Combining the four 3D one-loop gauge/Goldstone/ghost diagrams with $m_H = 0$ and $m_\chi = m_c = \sqrt{\xi_3}\, m_B$ ($m_B = g_3\phi_3$), we obtain in `src/mod1_symbolic_nielsen.py` (with $I_{VV}$ independently verified against direct partial fractions at $\xi_3 \in \{1/4, 1, 4, 9\}$):
- $VV$: $+\frac{9\xi_3 - 13\sqrt{\xi_3} + 10}{48\pi\phi_3(\sqrt{\xi_3}+1)} g_3$,
- $VS$ (total $H + \tilde H$ vertex $-2 g_3 B_i H\partial_i\chi$): $-\frac{32}{48\pi\phi_3(\sqrt{\xi_3}+1)} g_3 - \frac{8\sqrt{\xi_3}}{48\pi\phi_3} g_3$,
- $SS$ ($\tilde H\chi\chi$): $+\frac{\sqrt{\xi_3}}{48\pi\phi_3} g_3$,
- $GG$ ($\bar c c$): $-\frac{2\sqrt{\xi_3}}{48\pi\phi_3} g_3$.

Summing all four yields exact cancellation of $\xi_3$:
$$Z_{g,\mathrm{gauge}}^{\mathrm{3d}} = \frac{g_3}{48\pi\phi_3}\left[\frac{9\xi_3 - 13\sqrt{\xi_3} - 22 - 9\sqrt{\xi_3}(\sqrt{\xi_3}+1)}{\sqrt{\xi_3}+1}\right] = -\frac{22 g_3}{48\pi\phi_3},$$
plus the temporal adjoint scalar loop $Z_{B_0}^{\mathrm{3d}} = +\frac{h_3^2\phi_3^2}{48\pi(m_D^2 + h_3\phi_3^2)^{3/2}}$.
In $SU(2)_L\times U(1)_Y$-Higgs, summing $W^+$, $W^-$ ($g_W = g/2$), and $Z$ ($g_Z = \sqrt{g^2+g'^2}/2$) gives
$$Z_{\mathrm{NLO}}^{\mathrm{EW}} = -\frac{11\left(2g + \sqrt{g^2+g'^2}\right)}{48\pi\phi},$$
confirming Eq. (8) of `arXiv:2512.05565v2` (source L317) and Eqs. (3.29) and (B.20) of `arXiv:2601.05793v2` (source L1502).

### 2.4 Master-integral sign errors in Hirvonen et al. (`arXiv:2112.08912v2`)

Direct evaluation of the $d = 3 - 2\epsilon$ one-loop integrals gives:
- $I_1^3(m) = \int \frac{d^3p}{(2\pi)^3}\frac{1}{p^2+m^2} = \frac{\Gamma(-1/2)}{8\pi^{3/2}} m = -\frac{m}{4\pi}$ (whereas `arXiv:2112.08912v2` Eq. (B.24), source L3978, and `arXiv:2601.05793v2` Eq. (C.3), source L1546, print $+\frac{m}{4\pi}$ without the minus sign).
- $J_1(m_1, m_2) = \int \frac{d^3p}{(2\pi)^3}\frac{1}{(p^2+m_1^2)((p+k)^2+m_2^2)} = \frac{1}{4\pi(m_1+m_2)} - \frac{k^2}{12\pi(m_1+m_2)^3} + \mathcal{O}(k^4)$ (whereas `arXiv:2112.08912v2` Eq. (B.36), source L4164, prints $+\frac{k^2}{12\pi(m_1+m_2)^3}$, failing the equal-mass limit $J_1(m,m) = I_{SS}(m) = \frac{1}{8\pi m} - \frac{k^2}{96\pi m^3}$).

---

## 3. First-Principles Audit of `Phys. Rev. D 114, L031703 (2026)` / `arXiv:2512.05565v2`

In `arXiv:2512.05565v2` (`sources[2]` of `PC-2799`), the ultrasoft 3D SMEFT potential at $\lambda\sim g^3$ is decomposed as $V_{\mathrm{NLO}} = V_{\mathrm{NLO}}^0 + \sqrt{\xi}\, V_{\mathrm{NLO}}^\xi$, with $V_{\mathrm{NLO}}^0 = A\phi^2 + B\phi^2\ln(\phi/\bar\mu)$. We compute $V_2^{\mathrm{ultrasoft}}(\phi;\xi=0,m_h=m_G=0)$ directly from the `VSS`, `VGG`, `VVS`, and `VVV` topologies in $d=3-2\epsilon$ dimensions (checking `D_VVS(m,0,0)/H(m,0,0) = \frac{3}{4}(d-1) + \mathcal{O}(\epsilon^2)` and `D_VVV(1,1,R)` from raw tensor contraction at $R \in \{1, 3/2, 2\}$):

- **Exact pole cross-check:** $\left.V_2^{\mathrm{exact}}\right|_{1/\epsilon} = \frac{\phi^2}{128(4\pi)^2\epsilon}(51 g^4 - 18 g^2 g'^2 - 5 g'^4)$, matching $\frac{1}{2}\delta\bar\mu_{h,3}^2\phi^2$ in Croon et al. (`arXiv:2009.10080`, Eq. (B.123), source L4353) with zero residual for all $(g, g')$.
- **Exact $U(1)_Y$ doublet limit ($g\to 0$, $g' = 2g_D$):** $B_{\mathrm{exact}} = \frac{5}{2}\frac{g_D^4}{(4\pi)^2} = \frac{5 g'^4}{512\pi^2}$ (sum of `VVS` $= \frac{3}{2}$ and two complex-scalar `VSS` loops $= 2\times\frac{1}{2}=1$).
- **Exact discrepancy table vs `arXiv:2512.05565v2` Eqs. (13)–(15) (source L343–L361; $A$ in Eq. (14), $B$ in Eq. (15)):**

| Quantity (units of $g^4\phi^2/(1024\pi^2)$ except $B$) | Exact 3D $d=3-2\epsilon$ | `arXiv:2512.05565v2` |
|---|---|---|
| $512\pi^2\, B$ | $-51 g^4 + 18 g^2 g'^2 + 5 g'^4$ | $-17 g^4 + 18 g^2 g'^2 + 3 g'^4$ |
| $512\pi^2 (B_{\mathrm{exact}} - B_{\mathrm{PRD}})$ | — | $-34 g^4 + 2 g'^4$ (RG violation) |
| $\ln(m_W + m_Z)$ coeff ($R=m_Z/m_W$) | $0$ (cancels identically) | $(R^2-1)^2(2R^4+15R^2+3)/R^4$ |
| $\ln(2m_W + m_Z)$ coeff | $2(R^2-4)(R^4+12R^2+8)/R^2$ | $(R^2-4)(R^4+9R^2+4)/R^2$ |
| $\ln(m_Z/m_W)$ coeff | $2 R^2(R^2+3)$ | $3 R^4 + 8 R^2 - 8$ |

#### Certified Arb evaluations at $(g, g') = (0.65, 0.35)$, $\phi = \bar\mu = 1$ (normalized by $16\pi^2$)

| Limit | Exact 3D $d=3-2\epsilon$ (Arb ball) | `arXiv:2512.05565v2` Eqs. (13)–(15) (Arb ball) |
|---|---|---|
| SM $(0.65, 0.35)$ | `[-0.12058547173468737237 +/- 2.06e-21]` | `[0.14271353218105624997 +/- 7.33e-22]` (sign flip) |
| Pure $SU(2)$ $(0.65, 10^{-6})$ | `[-0.10640296285680348608 +/- 3.23e-21]` | `[0.17910654163595138191 +/- 1.89e-21]` (sign flip) |
| Pure $U(1)_Y$ $(10^{-6}, 0.35)$ | `[-0.0039589572237706812172 +/- 4.54e-23]` | `[-0.0026492907740898734448 +/- 2.97e-23]` |
| $\partial_{\ln\bar\mu} V_2$ (SM, unnormalized) | `[0.0016023737405452077041 +/- 1.59e-23]` | `[0.00040725871661394545935 +/- 3.50e-26]` |
| RG violation $\Delta(\partial_{\ln\bar\mu} V_2)$ | — | `[0.0011951150239312622447 +/- 3.42e-23]` |

#### Counterfactual 3D SMEFT bounce-action test if the printed `arXiv:2512.05565v2` $V_{\mathrm{NLO}}^0$ were used ($\bar\mu_3 = T_n$, $\mathcal{B}_{\mathrm{tot}}^{\mathrm{exact}} = 140$)

| $\Lambda$ (GeV) | $T_n$ (GeV) | $\mathcal{B}_0$ | $\mathcal{B}_1^{V,\mathrm{exact}}$ | $\mathcal{B}_1^{V,\mathrm{PRD}}$ | $\mathcal{B}_1^Z$ | $\Delta\mathcal{B}_1$ (PRD$-$exact) | $e^{-\Delta\mathcal{B}_1}$ | $\beta/H$ (exact / PRD) | $\Delta\mathcal{B}_{[0.5,2]T}$ (exact / PRD) | $\phi_{Z=0}/\phi_0$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 590 | 69.879 | 197.6307 | $-7.6522$ | $+2.4933$ | $-49.9785$ | $+10.1455$ | $3.93\times 10^{-5}$ | 576.7 / 673.3 | 11.9677 / 5.5873 | 0.0411 |
| 600 | 75.350 | 207.0659 | $-10.4252$ | $+3.7434$ | $-56.6407$ | $+14.1686$ | $7.02\times 10^{-7}$ | 862.1 / 1051.4 | 15.7263 / 6.4984 | 0.0454 |
| 610 | 79.804 | 217.0753 | $-13.7015$ | $+5.3419$ | $-63.3737$ | $+19.0434$ | $5.36\times 10^{-9}$ | 1197.3 / 1537.4 | 19.9728 / 7.0783 | 0.0493 |

**Important scoping note:** The shifts above quantify **only the counterfactual effect that the printed $V_{\mathrm{NLO}}^0$ formula (Eqs. (13)–(15), with $B$ in Eq. (15)) would have if inserted into our own 3D SMEFT calculation** at fixed $T_n$ (flipping the sign of $\mathcal{B}_1^V$, shifting $\mathcal{B}_1$ upward by $+10.15$ to $+19.04$, suppressing $e^{-\mathcal{B}}$ by $3.93\times 10^{-5}$ to $5.36\times 10^{-9}$, shifting $\beta/H$ upward by $+17\%$ to $+28\%$, and understating residual $\bar\mu_3 \in [0.5, 2]T_n$ variation by more than $2\times$). Because `arXiv:2512.05565v2` provides plotted curves without tabulated numerical values or public source code, this does **not** prove that the paper's numerical calculations used the printed erroneous expression rather than a correct internal expression; **the effect on the published numerical results of `arXiv:2512.05565v2` is left undetermined.** Separately, the exact zero-crossing $\phi_{Z=0}$ sits at $4.1\%$–$4.9\%$ of the bounce center value $\phi_0$, directly inside the bubble tail where Eq. (17) diverges.

### Additional verified errata in `arXiv:2512.05565v2` and companion `arXiv:2601.05793v2`

- **Invalid traditional bounce approximation (`2512.05565v2` Eq. (17), `2601.05793v2` Eq. (5.3)):** Dropping $\frac{1}{2}Z'(\phi)(\nabla\phi)^2$ to write $\nabla^2\phi = V'/Z(\phi)$ is invalid across the bubble wall/tail because $Z'(\phi) = +\frac{11(2g+\sqrt{g^2+g'^2})}{48\pi\phi^2}$ diverges as $\phi\to 0^+$ and $Z(\phi)$ crosses zero at $\phi_* = \frac{11(2g+\sqrt{g^2+g'^2})}{48\pi} > 0$. (Their strict $\mathcal{B}_0+\mathcal{B}_1$ expansion correctly uses the LO bounce $\phi_b$, avoiding this singularity.)
- **`2512.05565v2` main Eq. (5) (L292) & Supplemental Material Eq. (41) (SM L297):** Ghost matrix entry $M = \partial^2 + \frac{g'^2}{4}(H^\dagger\Phi_0 + \Phi_0^\dagger H)$ omits the factor $\xi$ (present in $M^{ab}, M^a, M^b$).
- **`2512.05565v2` Supplemental Material Eq. (42) (SM L302) vs Eqs. (44)–(45) (SM L312–L321):** Opposite sign convention in $D_\mu^{ab} = \partial_\mu\delta^{ab} - g f^{abc} A_\mu^c$ vs $W_{ij}^a = \partial_i A_j^a - \partial_j A_i^a + g\epsilon^{abc} A_i^b A_j^c$ and $D_i A_0^a = \partial_i A_0^a + g f^{abc} A_i^b A_0^c$. SM Eq. (60) (SM L456) omits `=` in $C_{J G c_Z}$.
- **`2601.05793v2`:** Eq. (3.16) (L540) prints $(p^2 - m_{cZ}^2)^{-1}$ (sign error; should be $+m_{cZ}^2$) and mixes $m_B/m_W$ labels; Eq. (4.11) (L697) prints $+\,C\,\partial_\phi V$ (opposite sign to Eq. (3.5), L475); Eqs. (4.16) and (4.18) (L721, L729) print $V_2$ in place of $V_3$; Eq. (4.23) (L771) omits the square on $v_{(1)}^2$; Eq. (C.79) (L1893) divides $\kappa_{1,2,3}$ by $T$ instead of multiplying by $T$ and prints $-271/27$ instead of $1/3 - 380/27 = -371/27$ for $\kappa_2$. *(Note: `arXiv:2601.05793v2` uses section-based equation numbering, e.g., `(3.16)`, `(4.11)`, `(5.3)`, `(B.19)`, `(B.20)`, `(C.3)`, `(C.79)`, with Appendix D ending at `(D.124)` and Appendix E at `(E.12)`.)*

---

## 4. Dark-Sector $U(1)_D$ Abelian Higgs 3D EFT & Full-EOS Wall Velocities *(Reproduction of Ou & Zhang, `arXiv:2612.12486v1`, 8 Dec 2026, with Auxiliary Arb/Scale Checks)*

*(**Reproduction, not a new result:** the `BP1`/`BP2` benchmark inputs [Table 2], 3D EFT LO/NLO wall velocities [Table 3], conventional one-loop finite-$\xi$ drifts [Sec. 4.2], small-$\xi$ loss of the one-loop `BP2` wall root [Sec. 4.3, where Ou & Zhang report no stable root for $\xi < 0.684$], and $\mathcal{B}_1$ surface-term argument [Sec. 5.2] are all due to **R. Ou and M. Zhang, `arXiv:2612.12486v1` (8 December 2026)**. New additions in this section are limited to the 80-dps Arb gauge-invariance certifications, explicit Yukawa-tail boundary residuals, $Q/Q_3$ scale-variation bands, large-$\xi$ shifted-minimum diagnostics $\phi_+(T) > 0$, and printed entropy-slope stability values $d\mathcal{R}/dv_w < 0$.)*

We reproduce the dark-sector $U(1)_D$ Abelian Higgs benchmarks `BP1` ($g_D = 0.11$, $\lambda = 3.1678\times 10^{-4}$, $\mu = 30\,\mathrm{GeV}$) and `BP2` ($g_D = 0.17$, $\lambda = 8.3521\times 10^{-4}$, $\mu = 2\,\mathrm{GeV}$) from Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026) using exact Arb constants $c = [-0.3487227363522909040041 \pm 2.77\times 10^{-23}]$, $\zeta'(-1)/\zeta(-1) = [1.985053724405411150567 \pm 3.60\times 10^{-23}]$, and $\zeta'(-3)/\zeta(-3) = [0.6454291629329161373300 \pm 3.70\times 10^{-23}]$, matching their Table 2 ($Q = 3782.999\,\mathrm{GeV}$ vs `3783`, $Q = 162.903\,\mathrm{GeV}$ vs `162.9`) and Table 3:

#### 4.1 Reproduction of `BP1`/`BP2` 3D EFT nucleation, thermodynamics, and full-EOS wall velocities (`arXiv:2612.12486v1`, Table 3)

| Benchmark & order | $\kappa = Q_3/T$ | $T_N$ (GeV) [pub] | $10^4\alpha_N$ [pub] | $\Psi_N$ [pub] | $\beta/H$ | $v_w$ full-EOS [pub] | $v_J$ | $v_w^{\mathrm{fit}}$ |
|---|---|---|---|---|---|---|---|---|
| `BP1` LO | `0.085818` | `544.7746` [`544.775`] | `0.1293` [`0.1293`] | `0.999962` [`0.999962`] | `95001.7` | **`0.57981`** [`0.57981`] | `0.57992` | `0.57995` |
| `BP1` NLO | `0.085818` | `545.4787` [`545.481`] | `0.1063` [`0.1063`] | `0.999968` [`0.999968`] | `147661.1` | **`0.57839`** [`0.57839`] | `0.57957` | `0.57971` |
| `BP2` LO | `0.183854` | `23.7590` [`23.7590`] | `0.6238` [`0.6238`] | `0.999818` [`0.999818`] | `42402.2` | **`0.58303`** [`0.58303`] | `0.58304` | `0.58278` |
| `BP2` NLO | `0.183854` | `23.8323` [`23.8323`] | `0.5067` [`0.5067`] | `0.999851` [`0.999851`] | `67024.5` | **`0.57966`** [`0.57966`] | `0.58226` | `0.58221` |

Note that all four wall velocities reproduce Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026) Table 3 to all five printed decimal places (`0.00000` rounded difference), and our added stability diagnostic confirms each selected hybrid wall satisfies exact entropy-production stability $d\mathcal{R}/dv_w < 0$ (`BP1` LO/NLO: $-2.22\times 10^{-5}, -1.98\times 10^{-5}$; `BP2` LO/NLO: $-1.11\times 10^{-4}, -9.79\times 10^{-5}$).

#### 4.2 Auxiliary Arb gauge-invariance certifications ($\xi_3 \in \{0, 0.5, 1, 5, 20\}$) and scale-variation bands *(new checks on reproduced benchmarks)*

- **`BP1`:** 80-dps Arb phase free-energy drift $\max_{\xi_3}|\Delta \mathcal{F}_{\mathrm{NLO}}| / |\Delta U_{\mathrm{LO}}| = 2.502\times 10^{-60}$; bounce action drift (with exact Yukawa boundary-tail completion for $U_{\mathrm{NLO}}^\xi$) $\max_{\xi_3}|\Delta \mathcal{B}_1| = 1.742\times 10^{-7}$ (uncompleted boundary term $1.228\times 10^{-4}$). At $Q/Q_0 \in \{0.5, 2.0\}$, $T_N \in [545.263, 545.699]\,\mathrm{GeV}$ and $10^4\alpha_N \in [0.1028, 0.1099]$.
- **`BP2`:** 80-dps Arb $\max_{\xi_3}|\Delta \mathcal{F}_{\mathrm{NLO}}| / |\Delta U_{\mathrm{LO}}| = 2.215\times 10^{-62}$; $\max_{\xi_3}|\Delta \mathcal{B}_1| = 1.467\times 10^{-7}$ (boundary term $1.359\times 10^{-4}$). At $Q/Q_0 \in \{0.5, 2.0\}$, $T_N \in [23.808, 23.857]\,\mathrm{GeV}$ and $10^4\alpha_N \in [0.4717, 0.5446]$.
- **Sensitivity to $Q_3$ away from the $T_c$-matched $\kappa$:** For both ultra-weak benchmarks, shifting $Q_3$ to $0.5\kappa T$ or $0.8\kappa T$ preserves well-behaved $\mathcal{B}_0+\mathcal{B}_1$ solutions (`BP1`: $T_N = 545.404, 545.429\,\mathrm{GeV}$; `BP2`: $T_N = 23.824, 23.826\,\mathrm{GeV}$), whereas raising $Q_3$ to $1.2\kappa T$ drives $\beta/H < 0$ (`BP1`: $T_N = 546.455\,\mathrm{GeV}$; `BP2`: $T_N = 23.917\,\mathrm{GeV}$) and doubling to $2.0\kappa T$ drives $\mathcal{B}_0+\mathcal{B}_1 < 0$ everywhere—directly confirming why $Q_3 = \kappa T$ must be matched via $T_c^{\mathrm{LO}} = T_c^{\mathrm{NLO}}$.

#### 4.3 Reproduction of conventional one-loop Arnold–Espinosa finite-$\xi$ drifts and `BP2` small-$\xi$ root loss (`arXiv:2612.12486v1`, Secs. 4.2–4.3)

Across $\xi \in [0, 20]$, we reproduce the conventional one-loop thermodynamic drifts reported in Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026, Sec. 4.2: they report $\Delta T_N = +0.42\%, \Delta\alpha_N = -20.32\%$ for `BP1` and $+0.85\%, -14.88\%$ for `BP2`; we obtain `BP1`: $\Delta T_N = +0.417\%$, $\Delta\alpha_N = -20.391\%$, $\Delta(\Delta p/p) = -53.350\%$; `BP2`: $\Delta T_N = +0.853\%$, $\Delta\alpha_N = -14.889\%$, $\Delta(\Delta p/p) = -39.487\%$). As an added numerical diagnostic, at large $\xi$ ($\xi = 5$ for `BP1`, $\xi = 20$ for `BP2`), the Arnold–Espinosa ring term induces a spurious negative curvature $V''_{\mathrm{conv}}(0,T;\xi) < 0$ shifting the symmetric minimum to $\phi_+(T) > 0$. On `BP2`, solving the full-EOS LTE equations **reproduces** the qualitative small-$\xi$ breakdown discovered by Ou & Zhang (`arXiv:2612.12486v1`, 8 December 2026, Sec. 4.3, where they report no stable $v_w$ for $\xi < 0.684$):

| `BP2` conv. 1-loop $\xi$ | $T_N$ (GeV) | $10^4\alpha_N$ | $\Psi_N$ | $v_J$ | $v_w$ full-EOS | $v_w^{\mathrm{fit}}$ |
|---|---|---|---|---|---|---|
| `0.0` (Landau) | `23.6382` | `0.6411` | `0.999813` | `0.58312` | **NONE** (no stable root) | `0.58285` |
| `0.5` | `23.6551` | `0.6397` | `0.999814` | `0.58311` | **NONE** (no stable root) | `0.58284` |
| `1.0` | `23.6663` | `0.6355` | `0.999815` | `0.58309` | `0.58306` | `0.58282` |
| `20.0` | `23.8399` | `0.5457` | `0.999840` | `0.58250` | `0.58017` | `0.58239` |

---

## 5. Bubble-Lifetime Distribution & Friedmann–JMAK Timescales (`arXiv:2608.30115v2`)

### 5.1 Normalization-defect theorem

For $\nu(t_L) = -\frac{1}{\mathcal{N}_\infty}\int_{t_0}^\infty dt_n\,\Gamma(t_n) a(t_n)^3 h'(t_n+t_L)$ with $\mathcal{N}_\infty = \int_{t_0}^\infty dt_n\,\Gamma(t_n) a(t_n)^3 h(t_n)$ and $h(t) \to h(\infty)$ as $t\to\infty$, Fubini's theorem gives
$$\int_0^\infty dt_L\,\nu(t_L) = \frac{1}{\mathcal{N}_\infty}\int_{t_0}^\infty dt_n\,\Gamma(t_n) a(t_n)^3 [h(t_n) - h(\infty)] = 1 - \frac{h(\infty)}{\mathcal{N}_\infty}\int_{t_0}^\infty dt_n\,\Gamma(t_n) a(t_n)^3.$$
Thus $\nu(t_L)$ is properly normalized if and only if $h(\infty) = 0$ (complete transition); for an incomplete or eternally inflating transition ($h(\infty)>0$), $\nu$ is strictly sub-normalized by the exact fraction of nucleation events whose surviving sites are never engulfed.

### 5.2 Exact moment ratio $\beta_\nu/\beta_2$ and Appendix A errata

For $\nu_{\mathrm{sim}}(\tilde t) = \frac{1}{2}\tilde t^2 e^{-\tilde t^3/6}$ with $\tilde t = \beta_2 t_L$, substituting $u = \tilde t^3/6$ yields $\langle \tilde t\rangle = 6^{1/3}\Gamma(4/3) = [1.622651459449668641839 \pm 8.66\times 10^{-23}]$, so
$$\frac{\beta_\nu}{\beta_2} = [0.6162752907757255632541 \pm 1.80\times 10^{-23}], \qquad \left(\frac{\beta_2}{\beta_\nu}\right)^3 = [4.272437656132376375863 \pm 2.86\times 10^{-22}],$$
a $>4.27\times$ factor in the cubic GW scale $(R_*\beta)^3$, quantifying the trailing `$\approx \beta_2$` remark appended to the exact closed form $\left[6^{1/3}\Gamma(4/3)\right]^{-1}\beta_2$ already printed in `arXiv:2608.30115v2` Eq. (5.7) (the 32nd numbered equation overall; source L357).

| JMAK regime | $h(\infty)$ | $\int_0^\infty \nu\,dt_L$ | $1 - \text{defect}_{\mathrm{exact}}$ | $\beta_1(t_p)$ | $\beta_\nu$ | $\beta_{\mathrm{eff}}$ |
|---|---|---|---|---|---|---|
| Exponential ($\beta_1 = 1$) | $9.9\times 10^{-305}$ | `1.00007` | `1.00000` | `1.000` | `1.00025` | `1.00099` |
| Incomplete pulse | `0.37713` | `0.62245` | `0.62245` (err $5.42\times 10^{-7}$) | — | `0.28897` | `0.35798` |
| Gaussian ($\log_{10}\Gamma_m = 6.0$) | $\approx 0$ | `1.00044` | `1.00000` | `+4.191` | `4.336` | `4.516` |
| Gaussian ($\log_{10}\Gamma_m = 3.0$) | $\approx 0$ | `1.00015` | `1.00000` | `+2.579` | `2.822` | `3.052` |
| Gaussian ($\log_{10}\Gamma_m = 1.0$) | $\approx 0$ | `1.00001` | `1.00000` | `+1.073` | `1.568` | `1.836` |
| Gaussian ($\log_{10}\Gamma_m = -0.5$) | $\approx 0$ | `0.99999` | `1.00000` | **`-0.643`** (sign flip) | `+0.644` | `0.879` |
| Simultaneous limit ($\sigma = 0.08$) | $\approx 0$ | — | — | — | `1.09179` | $\beta_\nu/\beta_{\mathrm{sim}} = 0.62122$ (exact `0.61628`) |

Verified errata in `arXiv:2608.30115v2` *(printed section-based equation numbers from the arXiv v2 PDF; source line numbers given as `L<num>`)*:
- Eq. (3.13) (L228): ODE index range prints $1 < n \le 3$ (omits $n = 1$; should be $1 \le n \le 3$).
- Eq. (5.2) (L297): upper limit of $n(t)$ prints $t_n$ instead of $t$.
- Eq. (A.4) (L429): xSM CP-even scalar mass matrix prints $\frac{1}{2}\lambda_{hs}^2\phi_{s,h}^2$ instead of $\frac{1}{2}\lambda_{hs}\phi_{s,h}^2$.
- Eq. (A.9) (L453): thermal statistic factor prints $(-1)^{s_i}$ (imaginary for fermions $s_i = \frac{1}{2}$) instead of $(-1)^{2 s_i}$.
- Eq. (A.10) (L457): $J_{B/F}$ integral mixes dummy variables $y$ and $k$.
- Eq. (A.12) (L473): $\Pi_h(T)$ prints $2\lambda_s$ instead of $2\lambda_{hs}$.
- **Confirmed exact:** Eq. (A.17) (L483) $\Pi_{A'}(T) = \frac{5}{12} g^2 T^2$ equals $\left(\frac{1}{3}\cdot 1^2 + \frac{1}{6}\big((\frac{1}{2})^2 + (-\frac{1}{2})^2\big)\right)g^2 T^2 = \frac{5}{12}g^2 T^2$ for complex scalar charge $Q_\Phi = 1$ and Weyl fermion charges $Q_L = +\frac{1}{2}, Q_R = -\frac{1}{2}$.

---

## 6. Honest Scope & Open Limitations

- Strictly a **partial result** on `PC-002799`: full gauge independence of the statistical/dynamical fluctuation prefactor $A_{\mathrm{stat}}\cdot A_{\mathrm{dyn}}$ in 3D thermal SMEFT, non-equilibrium $W/Z$/gluon collision-kernel gauge independence beyond LTE, higher-order $\mathcal{O}(\xi)$ and $\mathcal{O}(g^5)$ derivative terms, non-perturbative magnetic-sector physics (Linde problem), and formal proof-assistant verification remain open.
- Conventional 1-loop scans in `src/mod3_abelian_higgs_eft.py` replicate the Arnold–Espinosa one-loop prescription of `arXiv:2612.12486v1`; full 4D non-zero Matsubara two-loop sum-integrals (as in Sec. 3.3 of `arXiv:2612.12486v1`) are not re-evaluated.
- All `python-flint` Arb balls provide rigorous outward-rounded arithmetic on the stated expressions; ODE shooting (`DOP853`) and numerical quadrature (`scipy.integrate.quad`) are verified by tolerances, boundary-term checks, and independent agreement with published benchmarks, not interval ODE enclosures.
- The `arXiv:2512.05565v2` bounce-action, nucleation-rate, $\beta/H$, and $\bar\mu_3$-variation shifts test only the counterfactual effect of inserting the printed Eqs. (13)–(15) formula (with $B$ in Eq. (15)) into our own 3D SMEFT calculation; whether the paper's published plots used that printed formula numerically (and hence any effect on the paper's published numerical results) is left undetermined.

---

## 7. Primary Sources Opened and Cited

1. D. Metaxas and E. J. Weinberg, *Gauge independence of the bubble nucleation rate in theories with radiative symmetry breaking*, Phys. Rev. D 53, 836 (1996), [arXiv:hep-ph/9507381v1](https://arxiv.org/abs/hep-ph/9507381v1).
2. K. Kajantie, M. Laine, K. Rummukainen, and M. Shaposhnikov, *Generic rules for high temperature dimensional reduction and their application to the standard model*, Nucl. Phys. B 458, 90 (1996), [arXiv:hep-ph/9508379](https://arxiv.org/abs/hep-ph/9508379).
3. H. H. Patel and M. J. Ramsey-Musolf, *Baryon Washout, Electroweak Phase Transition, and Perturbation Theory*, JHEP 07 (2011) 029, [arXiv:1101.4665v2](https://arxiv.org/abs/1101.4665v2).
4. D. Croon, O. Gould, P. Schicho, T. V. I. Tenkanen, and G. White, *Theoretical uncertainties for cosmological first-order phase transitions*, JHEP 04 (2021) 055, [arXiv:2009.10080](https://arxiv.org/abs/2009.10080).
5. O. Gould and T. V. I. Tenkanen, *On the perturbative expansion at high temperature and implications for cosmological phase transitions*, JHEP 06 (2021) 069, [arXiv:2104.04399v2](https://arxiv.org/abs/2104.04399v2).
6. J. Löfgren, M. J. Ramsey-Musolf, P. Schicho, and T. V. I. Tenkanen, *Nucleation at finite temperature: a gauge-invariant, perturbative framework*, Phys. Rev. Lett. 130, 251801 (2023), [arXiv:2112.05472v2](https://arxiv.org/abs/2112.05472v2).
7. J. Hirvonen, J. Löfgren, M. J. Ramsey-Musolf, P. Schicho, and T. V. I. Tenkanen, *Computing the gauge-invariant bubble nucleation rate in finite temperature effective field theory*, JHEP 07 (2022) 135, [arXiv:2112.08912v2](https://arxiv.org/abs/2112.08912v2).
8. J. van de Vis, P. Schicho, L. Niemi, B. Laurent, J. Hirvonen, and O. Gould, *WallGo investigates: Theoretical uncertainties in the bubble wall velocity*, JHEP 04 (2026) 041, [arXiv:2510.27691v2](https://arxiv.org/abs/2510.27691v2).
9. J. Liu, R. Qin, and L. Bian, *Gauge-Invariant Bubble Nucleation and Gravitational Waves from First-Order Electroweak Phase Transitions*, Phys. Rev. D 114, L031703 (2026), [arXiv:2512.05565v2](https://arxiv.org/abs/2512.05565v2).
10. J. Liu, R. Qin, and L. Bian, *Towards Accurate Gravitational Wave Predictions: Gauge-Invariant Nucleation in the Electroweak Phase Transition*, [arXiv:2601.05793v2](https://arxiv.org/abs/2601.05793v2).
11. W.-Z. Feng and Z.-H. Zhang, *Gauge-independent gravitational waves from a minimal dark $U(1)$ sector with viable dark matter candidates*, [arXiv:2602.14866v3](https://arxiv.org/abs/2602.14866v3).
12. W. Searle and C. Balázs, *Building a Better Beta: Nucleation and Timescales in Cosmological Phase Transitions*, [arXiv:2608.30115v2](https://arxiv.org/abs/2608.30115v2).
13. R. Ou and M. Zhang, *Gauge dependence in bubble wall velocity calculation: a local thermal equilibrium study*, [arXiv:2612.12486v1](https://arxiv.org/abs/2612.12486v1).
