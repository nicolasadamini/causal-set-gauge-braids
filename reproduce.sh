#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CC="${CC:-cc}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$ROOT/bin" "$ROOT/results"

echo "=== [1/14] U(1) Causal-Link Gauge Invariance & Aharonov-Bohm Holonomy ==="
"$CC" -O3 "$ROOT/src/u1_ab_causal_set.c" -lm -o "$ROOT/bin/u1_ab_causal_set"
"$ROOT/bin/u1_ab_causal_set" | tee "$ROOT/results/01_u1_ab_causal_set.txt"

echo "=== [2/14] 3+1D Non-Lattice Diamond/Crown Maxwell Action ==="
"$CC" -O3 "$ROOT/src/maxwell_causal_set_3p1d.c" -lm -o "$ROOT/bin/maxwell_causal_set_3p1d"
"$ROOT/bin/maxwell_causal_set_3p1d" | tee "$ROOT/results/02_maxwell_causal_set_3p1d.txt"

echo "=== [3/14] 3+1D Non-Abelian SU(3) Color Links, Self-Coupling & Confinement ==="
"$CC" -O3 "$ROOT/src/su3_causal_set_3p1d.c" -lm -o "$ROOT/bin/su3_causal_set_3p1d"
"$ROOT/bin/su3_causal_set_3p1d" | tee "$ROOT/results/03_su3_causal_set_3p1d.txt"

echo "=== [4/14] Exact 15-Digit 3+1D Causal-Set Ward-Takahashi Identity ==="
"$CC" -O3 "$ROOT/src/ward_identity_causal_set.c" -lm -o "$ROOT/bin/ward_identity_causal_set"
"$ROOT/bin/ward_identity_causal_set" | tee "$ROOT/results/04_ward_identity_causal_set.txt"

echo "=== [5/14] Chiral Electroweak SU(2)_L x U(1)_Y, Higgs & Anomaly Cancellation ==="
"$PYTHON" "$ROOT/src/electroweak_higgs_anomalies.py" | tee "$ROOT/results/05_electroweak_higgs_anomalies.txt"

echo "=== [6/14] Live Free-Form 3+1D Soliton Self-Healing & Poisson-Void Tunneling ==="
"$CC" -O3 "$ROOT/src/live_3d_soliton_selfheal.c" -lm -o "$ROOT/bin/live_3d_soliton_selfheal"
"$ROOT/bin/live_3d_soliton_selfheal" | tee "$ROOT/results/06_live_3d_soliton_selfheal.txt"

echo "=== [7/14] 3+1D CRN Framed-Link Derrick Equilibrium Radius r_c* ==="
"$CC" -O3 "$ROOT/src/braid_rc_equilibrium_crn.c" -lm -o "$ROOT/bin/braid_rc_equilibrium_crn"
"$ROOT/bin/braid_rc_equilibrium_crn" | tee "$ROOT/results/07_braid_rc_equilibrium_crn.txt"

echo "=== [8/14] 3+1D P_4 Braidon WKB Instanton Lifetime Check ==="
"$CC" -O3 "$ROOT/src/p4_braidon_stability.c" -lm -o "$ROOT/bin/p4_braidon_stability"
"$ROOT/bin/p4_braidon_stability" | tee "$ROOT/results/08_p4_braidon_stability.txt"

echo "=== [9/14] 2-Loop SM + B_4 Pati-Salam Gauge Unification & Proton Decay Audit ==="
"$PYTHON" "$ROOT/src/b4_pati_salam_unification_rg.py" | tee "$ROOT/results/09_b4_pati_salam_unification_rg.txt"

echo "=== [10/14] B_4 CKM/PMNS, Thermal Leptogenesis & P_4 Dark Matter Audit ==="
"$PYTHON" "$ROOT/src/b4_neutrinos_dm_baryogenesis.py" | tee "$ROOT/results/10_b4_neutrinos_dm_baryogenesis.txt"

echo "=== [11/14] Koide Q = 2/3 & Phase theta_0 = 2/9 Structural Audit ==="
"$PYTHON" "$ROOT/src/b4_koide_z3_audit.py" | tee "$ROOT/results/11_b4_koide_z3_audit.txt"

echo "=== [12/14] 2-Loop Higgs Veltman Hierarchy & B-L Scalar Portal Audit ==="
"$PYTHON" "$ROOT/src/higgs_veltman_portal_audit.py" | tee "$ROOT/results/12_higgs_veltman_portal_audit.txt"

echo "=== [13/14] Linked 3+1D Causal-Link Braid Topology vs. Giant Poisson Void ==="
"$CC" -O3 "$ROOT/src/linked_causal_braid_3d.c" -lm -o "$ROOT/bin/linked_causal_braid_3d"
"$ROOT/bin/linked_causal_braid_3d" | tee "$ROOT/results/13_linked_causal_braid_3d.txt"

echo "=== [14/14] Three-Mechanism Non-SUSY Higgs Hierarchy Audit ==="
"$PYTHON" "$ROOT/src/higgs_hierarchy_mechanisms.py" | tee "$ROOT/results/14_higgs_hierarchy_mechanisms.txt"

echo "=== [15/24] 3-Site MCHM14 Exact 125.25 GeV Composite Higgs ==="
"$CC" -O3 "$ROOT/src/b4_3site_mchm14_exact125.c" -lm -o "$ROOT/bin/b4_3site_mchm14_exact125"
"$ROOT/bin/b4_3site_mchm14_exact125" | tee "$ROOT/results/15_b4_3site_mchm14_exact125.txt"

echo "=== [16/24] Single-Action 3+1D Live Braid + Gravity ==="
"$CC" -O3 "$ROOT/src/coupled_braid_bd_3p1d.c" -lm -o "$ROOT/bin/coupled_braid_bd_3p1d"
"$ROOT/bin/coupled_braid_bd_3p1d" | tee "$ROOT/results/16_coupled_braid_bd_3p1d.txt"

echo "=== [17/24] Skyrme Stiffness & B_4 Fermion Spectrum Audit ==="
"$PYTHON" "$ROOT/src/b4_stiffness_and_fermions.py" | tee "$ROOT/results/17_b4_stiffness_and_fermions.txt"

echo "=== [18/24] Full 10-Component Spin-2 GR + Live Braids ==="
"$CC" -O3 "$ROOT/src/spin2_tensor_gr_braids.c" -lm -o "$ROOT/bin/spin2_tensor_gr_braids"
"$ROOT/bin/spin2_tensor_gr_braids" | tee "$ROOT/results/18_spin2_tensor_gr_braids.txt"

echo "=== [19/24] 2-Loop Sp(4) Transmutation & 8-Observable 2024 FCNC/EDM Gauntlet ==="
"$PYTHON" "$ROOT/src/b4_rg_and_fcnc_gauntlet.py" | tee "$ROOT/results/19_b4_rg_and_fcnc_gauntlet.txt"

echo "=== [20/24] Non-Lattice 4D SU(3) Confinement on Irregular Causal Mesh ==="
"$CC" -O3 "$ROOT/src/nonlattice_su3_confinement.c" -lm -o "$ROOT/bin/nonlattice_su3_confinement"
"$ROOT/bin/nonlattice_su3_confinement" | tee "$ROOT/results/20_nonlattice_su3_confinement.txt"

echo "=== [21/24] Topological B_3<B_4 -> U(2)^3, 2-Loop Pati-Salam Unification & DM ==="
"$PYTHON" "$ROOT/src/b4_flavor_ps_dm.py" | tee "$ROOT/results/21_b4_flavor_ps_dm.txt"

echo "=== [22/24] Nonlinear 1PN Perihelion Precession on Live 3+1D Braid ==="
"$CC" -O3 "$ROOT/src/nonlinear_braid_inspiral.c" -lm -o "$ROOT/bin/nonlinear_braid_inspiral"
"$ROOT/bin/nonlinear_braid_inspiral" | tee "$ROOT/results/22_nonlinear_1pn_braid_precession.txt"

echo "=== [23/24] Live 3+1D Binary Braid GW Inspiral, Kepler Chirp & Merger ==="
"$CC" -O3 "$ROOT/src/test_12b_inspiral.c" -lm -o "$ROOT/bin/test_12b_inspiral"
"$ROOT/bin/test_12b_inspiral" 5200 | tee "$ROOT/results/23_binary_braid_gw_inspiral.txt"

echo "=== [24/30] Type-I Seesaw, Thermal Leptogenesis & Isocurvature DM Selection ==="
"$PYTHON" "$ROOT/src/action13_seesaw_leptogenesis_inflation.py" | tee "$ROOT/results/24_b4_seesaw_leptogenesis_inflation.txt"

echo "=== [25/30] B_4 Left-Right Parity Strong CP & Universal-Seesaw Audit ==="
"$PYTHON" "$ROOT/src/action15_strongcp_yukawa.py" | tee "$ROOT/results/25_b4_strongcp_yukawa.txt"

echo "=== [26/30] Strict P_LR Strong CP (theta ~ 2e-15), 19/19 Flavor & 10/10 2024 FCNC Closure ==="
"$PYTHON" "$ROOT/src/action18_plr_yukawa_fcnc_closure.py" | tee "$ROOT/results/26_b4_plr_yukawa_fcnc_closure.txt"

echo "=== [27/30] 3D Skyrme-Faddeev B_4 Flux-Tube Energetics & Walking Sp(4) Fixed Point ==="
"$PYTHON" "$ROOT/src/action20_b4_braid_energetics_cusp.py" | tee "$ROOT/results/27_b4_braid_energetics_cusp.txt"

echo "=== [28/30] Free-Length 3D Tight B_4 Knots & Zero-Knob Wilson-Loop Cusp Cabibbo Derivation ==="
"$PYTHON" "$ROOT/src/action22_tight_b4_knots_cabibbo.py" | tee "$ROOT/results/28_tight_b4_knots_cabibbo.txt"

echo "=== [29/30] Single-Substance 4D Causal-Set Framed Braid (Seam #1) ==="
"$PYTHON" "$ROOT/src/action25_causal_braid_seam1.py" | tee "$ROOT/results/29_single_substance_causal_braid.txt"

echo "=== [30/30] Four-Lock Uniqueness Proof of N_g = 3 Generations (Seam #3) ==="
"$PYTHON" "$ROOT/src/action28_why_three_generations.py" | tee "$ROOT/results/30_b4_three_generations_seam3.txt"

echo "=== ALL 30 BENCHMARKS COMPLETED SUCCESSFULLY ==="
