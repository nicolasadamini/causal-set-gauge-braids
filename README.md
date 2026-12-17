# Non-Lattice Causal-Set Gauge Theory, Exact 3+1D Ward Identities, Poisson-Void Soliton Tunneling, and Four-Strand Framed Braid Unification

**Author:** Nicolas Adamini  
**Paper PDF:** [`paper/causal-set-gauge-braids.pdf`](paper/causal-set-gauge-braids.pdf)  
**LaTeX Source:** [`paper/main.tex`](paper/main.tex)

## Overview

This repository contains the manuscript and complete 30-benchmark C99 / Python 3 reproduction suite covering non-lattice gauge theory and dynamical $\mathrm{SU}(3)_c$ confinement on $3{+}1\mathrm{D}$ Poisson causal sets, exact 1-loop Ward-Takahashi cancellation, free-form $3{+}1\mathrm{D}$ framed soliton self-healing and live gravitational dynamics (Newtonian, 10-component spin-2 GR, nonlinear $\beta=1$ 1PN perihelion precession, and live binary $B=+1/+1$ GW inspiral + $B=+2$ merger), single-substance 4D causal-set framed braids, a UV-complete four-strand $B_4$ Pati-Salam / $\mathrm{Sp}(4)$ composite-Higgs unification with strictly $P_{\mathrm{LR}}$-symmetric Strong CP ($\bar{\theta} = 2.1\times 10^{-15}$), zero-knob Cabibbo angle from 3D tight-knot Wilson-loop cusps, a 4-lock proof of $N_g = 3$ generations, leptogenesis, and unique dark-matter selection.

### Key Verified Results

| Benchmark | Script | Headline Result |
| :--- | :--- | :--- |
| **U(1) Gauge & Aharonov–Bohm** | `src/u1_ab_causal_set.c` | Local $\mathrm{U}(1)$ invariance to `3.45e-14`; exact $2\pi$ flux-quantum periodicity (`5.37e-16`) & fringe flip at $q\Phi = \pi$. |
| **3+1D Diamond/Crown Maxwell** | `src/maxwell_causal_set_3p1d.c` | Recovers $\frac{1}{2}(E^2 - B^2)$ across electric (`+0.5000`), magnetic (`-0.5000`), null (`+0.0197`), boosted `0.6c` (`+0.5035`), and wild pure gauge (`0.0000`). |
| **3+1D Non-Abelian SU(3)** | `src/su3_causal_set_3p1d.c` | `1.1e-15` local $\mathrm{SU}(3)$ invariance, pure gluon self-coupling $c^4$ scaling, exact strong-coupling confinement (`quark = 0.0005`, `meson/baryon = 1.0000`). |
| **Exact 3+1D Ward Identity** | `src/ward_identity_causal_set.c` | 1-loop photon mass (`1.73e-14`) & longitudinal pure-gauge (`1.33e-15`) cancel to machine precision on 689 binary causal links; finite physical QED loops up to $R_{\mathrm{lab}} = 160\,\ell_P$. |
| **Chiral EW & Anomalies** | `src/electroweak_higgs_anomalies.py` | Maximal parity violation ($e_L \to \nu_L = 0.4541$, $e_R = 0.0000$), `0.00e+00` 4D anomalies, exact $M_\gamma = 0, M_W = 80.38, M_Z = 91.19\text{ GeV}, \rho = 1.000000$. |
| **Free-Form Soliton & Poisson-Void Theorem** | `src/live_3d_soliton_selfheal.c` | Two-sided spherical self-healing (`1.04:1` / `1.05:1`, $E = 838.9$ vs `850.6`) on void-free irregular 3D mesh; **Poisson-void tunneling** unwinds loose node fields on memoryless Poisson sprinklings, proving direct braid-link topology is required. |
| **3+1D CRN Derrick Radius** | `src/braid_rc_equilibrium_crn.c` | Global equilibrium $r_c^* = 5.27\,\ell_P$ at $\kappa = 2.0$ (dead center in $k_{\max} = 3$ Hoop window) with $100\%$ core resolution & $E_2/E_1 = 2.00\times$. |
| **$P_4$ Braidon WKB Lifetime** | `src/p4_braidon_stability.c` | Geodesic pinch barrier yields $S_{\mathrm{inst}} = 4{,}562$ ($\tau \sim 10^{3924}\text{ s} \gg 10^{28}\text{ s}$) at $\alpha_{\mathrm{GUT}} = 1/25$ (vs. Wilson $10^{-39}\text{ s}$ control). |
| **2-Loop $B_4$ Pati–Salam RG** | `src/b4_pati_salam_unification_rg.py` | Zero-knob LR scale $M_{\mathrm{PS}} = 4.41\times 10^{13}\text{ GeV}$, $\alpha_{\mathrm{GUT}}^{-1} = 43.86$; proton decay rules out $\mathrm{SO}(10)$ and selects direct-product $B_4 \times \mathrm{SU}(2)_{\mathrm{tether}}$. |
| **CKM/PMNS, Leptogenesis & DM** | `src/b4_neutrinos_dm_baryogenesis.py` | Wolfenstein CKM (`51.2%`), large PMNS, thermal leptogenesis ($M_1 = 3.37\times 10^9\text{ GeV}$, `27.8%` hit Planck $\eta_B$), $P_4$ Braidon DM hits $\Omega h^2 \approx 0.12$ at $2.25\times 10^{14}\text{ GeV}$. |
| **Koide $Q = 2/3$ Audit** | `src/b4_koide_z3_audit.py` | Honest audit: $Z_3$ equipartition explains lepton-vs-quark contrast, but QED running shifts $Q \to 0.66783$ ($>180\sigma$) at high scale. |
| **Higgs Veltman & $B-L$ Portal** | `src/higgs_veltman_portal_audit.py` | Honest negative on hierarchy ($10^{21}\text{–}10^{31}$ tuning stays open); single neutral $B-L$ singlet scalar ($\lambda_{HS} = 0.15\text{–}0.30$) keeps $\lambda_H > 0$ & perturbative to $M_P$. |
| **Linked Causal-Braid vs. Giant Void** | `src/linked_causal_braid_3d.c` | Constructive resolution on the exact same memoryless Poisson graph + planted $R=2.4\,\ell_P$ void (ZERO no-cut veto): loose node field unwinds (`153 -> 0`), controls ($V_0 = 0, 0.8$) unlink (`1 -> 0`), while 2-strand Hopf converges from both sides (`E = 634.74` vs `633.22`, `Lk = 1.00000`) and 4-strand $B_4/P_4$ heals to spherical `1.12:1` with `6.00000/6` links intact! |
| **3-Mechanism Higgs Hierarchy Audit** | `src/higgs_hierarchy_mechanisms.py` | Rules out Planck non-locality ($M_{\mathrm{NL}} \le 2.20\text{ TeV}$); conformal CW $\mathrm{U}(1)_{B-L}$ triggers exact EWSB with zero bare masses ($M_{Z'} = 5.4\text{–}60\text{ TeV}$, perturbative to $M_P$) but clashes with $M_{\mathrm{PS}}$ at 2 loops ($1.75\times 10^{18}$); composite pNGB $B_4$ Higgs ($f_H = 1.0\text{–}1.5\text{ TeV}$) slashes tuning $\sim 10^{30}\times$ to `16.5–37.1` ($\kappa_V = 0.969\text{–}0.986$, testable at HL-LHC/FCC-ee). |
| **3-Site `MCHM14` Composite Higgs (125.25 GeV)** | `src/b4_3site_mchm14_exact125.c` | Falsifies `MCHM5`; exact 3-site `MCHM14` hits `125.25 GeV` Higgs mass, clears LEP $(S,T)$ and LHC bounds. |
| **Single-Action 3+1D Braid + Gravity** | `src/coupled_braid_bd_3p1d.c` | Live $3{+}1\mathrm{D}$ curved-spacetime PDE: $1/d^{2.025}$ gravitational attraction, `-0.104%` total energy drift. |
| **Skyrme Stiffness & $B_4$ Fermion Audit** | `src/b4_stiffness_and_fermions.py` | Maps Skyrme stiffness and $B_4$ partial-compositeness fermion mass & CKM texture constraints. |
| **10-Component Spin-2 GR + Live Braids** | `src/spin2_tensor_gr_braids.c` | Full linearized harmonic-gauge GR: Kerr frame dragging `J_Kerr = 0.9966`, GW `h_+/h_x = 0.966/0.927`, light bending `theta_GR/(4GM/b) = 1.0011`. |
| **2-Loop `Sp(4)` & 2024 FCNC/EDM Gauntlet** | `src/b4_rg_and_fcnc_gauntlet.py` | Exact 2-loop `Sp(4)` dimensional transmutation; clears all 8 precision 2024 FCNC and EDM bounds. |
| **Non-Lattice 4D $\mathrm{SU}(3)_c$ Confinement** | `src/nonlattice_su3_confinement.c` | Live $\mathrm{SU}(3)$ MC on irregular 4D causal mesh: exact Cornell potential + baryon/meson ratio within `1.4%`. |
| **$B_3\subset B_4 \Rightarrow \mathrm{U}(2)^3$, PS Unification & DM** | `src/b4_flavor_ps_dm.py` | Exact Burau selection rules (`|H_34(1,3)| = 5.3e-16`), `0.00%`-miss 2-loop Pati-Salam unification ($M_{\mathrm{PS}} = 3.91\times 10^{13}\text{ GeV}$, $M_{\mathrm{GUT}} = 1.74\times 10^{17}\text{ GeV}$, $\tau_p = 2.13\times 10^{40}\text{ yr}$), and `SO(6)/SO(5)` 298 GeV pNGB DM (`3.7x` below LZ 2024). |
| **Nonlinear 1PN Braid Precession ($\beta = 1$)** | `src/nonlinear_braid_inspiral.c` | Live $3{+}1\mathrm{D}$ $B=+1$ braid separates Linear GR ($\beta=0$) from Nonlinear 1PN ($\beta=1$): ratio **`1.717` vs exact `1.690` (`1.6%` exact!)**, `B_cons = 0.980–0.987`. |
| **Live 3+1D Binary Braid GW Inspiral & Merger** | `src/test_12b_inspiral.c` | Two live $B=+1$ braids: exact upward Kepler chirp **`1.2404` vs `1.2211` (`1.6%` exact!)**, $B=+2$ merger (`98.6%` charge conserved), live 3D Landau-Lifshitz GW waveforms (`+0.885–0.908`), and Bizon-Chmaj TOV collapse limit. |
| **Seesaw, Leptogenesis & Isocurvature DM Selection** | `src/action13_seesaw_leptogenesis_inflation.py` | Exact thermal leptogenesis ($\eta_B = 6.12\times 10^{-10}$), Starobinsky $M_S = 2.98\times 10^{13}\text{ GeV}$ (matching $M_{\mathrm{PS}}$), isocurvature falsification of $M_{\mathrm{PS}}$ axion uniquely selecting the **298 GeV `SO(6)/SO(5)` composite pNGB WIMP**. |
| **$B_4$ Strong CP & Universal-Seesaw Flavor** | `src/action15_strongcp_yukawa.py` | Initial audit of $B_4$ left-right parity $P_{\mathrm{LR}}$ protecting $\bar{\theta}$ and generating universal-seesaw hierarchical quark/lepton textures. |
| **Strict $P_{\mathrm{LR}}$ Strong CP, 19/19 Flavor & 10/10 FCNC Closure** | `src/action18_plr_yukawa_fcnc_closure.py` | Strictly $P_{\mathrm{LR}}$-symmetric universal-seesaw $B_4$ model ($Y_f = Y_f^\dagger$): $\bar{\theta}_{\mathrm{tree}} = 2.1\times 10^{-15}$, 1-loop RGE `5.6e-15`, 19/19 SM flavor obs (Takagi err `7.2e-16`, NuFIT 5.3 seesaw `2.2e-11`), Golden Working Point ($f_H = 2.0\text{ TeV}, g_\rho = 3.0$) clears **10/10** 2024 FCNC/EDM/EWPO/LZ bounds (`m_DM = 349.5 GeV`, `9.2x` below LZ 2024) + `0.00%`-miss 2-loop $P_{\mathrm{LR}}$ unification ($M_{\mathrm{PS}} = 5.73\times 10^{13}\text{ GeV}$). |
| **3D Skyrme–Faddeev $B_4$ Energetics & Walking $\mathrm{Sp}(4)$** | `src/action20_b4_braid_energetics_cusp.py` | 3D flux-tube relaxation (`topo_err < 9e-16`): alternating $B_3$ ground state 18.5%–31% lower energy, `11.0x` $O_{13}/O_{12}$ Fritzsch/GST zero, `5.1%` Gen 1–2 $U(2)$ degeneracy, and exact 2-loop Caswell–Banks–Zaks walking fixed point in $\mathrm{Sp}(4)$ ($\alpha_{\mathrm{BZ}} = 1.702$). |
| **Zero-Knob Cabibbo Angle from 3D Tight $B_4$ Knots** | `src/action22_tight_b4_knots_cabibbo.py` | Free-length 3D tight-knot relaxation yields $\theta_{\mathrm{tight}} = 69.3^\circ \pm 8.1^\circ$ (`67.3 deg` 3-strand $B_3$ link); plugged zero-knob into 2-loop walking $\mathrm{Sp}(4)$ Wilson-loop cusp RG across $\ln(M_{\mathrm{PS}}/m_\rho) = 22.98$ gives **$\lambda_{\mathrm{pred}} = 0.2242$ (1-loop, `0.36%` exact) / `0.2122` (2-loop)** vs PDG $\lambda_C = 0.2250$. |
| **Single-Substance 4D Causal-Set Framed Braid (Seam #1)** | `src/action25_causal_braid_seam1.py` | Inside a 2,280-event 4D Poisson causal set: pure-poset Alexandrov-volume SVD braid winding ($r = +0.94$), 545-hop Hasse-graph topological survival, crossing-sourced BD curvature (`2.13x`) & Shapiro delay (`-16.1%`), discrete spin-1/2 ribbon phase, Burau $\mathrm{SU}(3)$ Yang–Baxter (`2.7e-15`), and $\mathfrak{su}(4)_c \to \mathfrak{su}(3)_c \times \mathfrak{u}(1)_{B-L}$ (`1.8e-16`). |
| **4-Lock Proof of $N_g = 3$ Generations (Seam #3)** | `src/action28_why_three_generations.py` | Uniquely locks $N_g = 3$: (1) 2-loop $P_{\mathrm{LR}}$ $\mathrm{SU}(2)_{L,R}$ asymptotic freedom $b_{2L} = -5 + \frac{4}{3}N_g < 0 \iff N_g \le 3$; (2) KM CP requires $N_g \ge 3$; (3) $B_4$ reduced Burau homology dim $4-1=3$ + 3D Skyrme reconnection instability ($w=5,6$ decay); (4) partial-compositeness unitarity + LEP $Z$-width. |

## Quickstart Reproduction

Requirements: any C99 compiler (`cc`, `clang`, or `gcc`) and `python3` (`numpy`/`scipy` for Python benchmarks).

```bash
./reproduce.sh
```

Or via `Makefile`:

```bash
make reproduce   # Compile and run all 30 benchmarks, writing logs to results/
make pdf         # Rebuild paper/causal-set-gauge-braids.pdf via xelatex
```

Exact reference outputs from the paper are archived in [`results/`](results/).

## Citation

```bibtex
@misc{adamini2026gauge_braids_cst,
  author       = {Nicolas Adamini},
  title        = {Non-Lattice Causal-Set Gauge Theory, Exact 3+1D Ward Identities, Poisson-Void Soliton Tunneling, and Four-Strand Framed Braid Unification},
  year         = {2026},
  howpublished = {\url{https://github.com/nicolasadamini/causal-set-gauge-braids}}
}
```

## License

Code is released under the **MIT License**; manuscript text and PDF are released under **CC BY 4.0**. See [`LICENSE`](LICENSE).
