# Non-Lattice Causal-Set Gauge Theory, Exact 3+1D Ward Identities, Poisson-Void Soliton Tunneling, and Four-Strand Framed Braid Unification

**Author:** Nicolas Adamini  
**Paper PDF:** [`paper/causal-set-gauge-braids.pdf`](paper/causal-set-gauge-braids.pdf)  
**LaTeX Source:** [`paper/main.tex`](paper/main.tex)

## Overview

This repository contains the manuscript and complete 14-benchmark C99 / Python 3 reproduction suite covering non-lattice gauge theory on 3+1D Poisson causal sets, exact 1-loop Ward–Takahashi cancellation, free-form 3+1D framed soliton self-healing (the Poisson-void tunneling theorem and its constructive linked-braid resolution), and a quantitative audit of four-strand $B_4(\mathrm{SU}(4)_c) \times \mathrm{SU}(2)_{\mathrm{tether}}$ Pati–Salam matter unification.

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

## Quickstart Reproduction

Requirements: any C99 compiler (`cc`, `clang`, or `gcc`) and `python3` (standard library only, zero `pip` packages).

```bash
./reproduce.sh
```

Or via `Makefile`:

```bash
make reproduce   # Compile and run all 14 benchmarks, writing logs to results/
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
