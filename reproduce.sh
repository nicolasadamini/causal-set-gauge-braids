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

echo "=== ALL 14 BENCHMARKS COMPLETED SUCCESSFULLY ==="
