"""M161: SrH and BaH 6s4p2d bond-direction curvature and frequency at Re.

Uses the S-metric bond_curvature helper (3 energies + 2 orbital gradients
plus the analytic orbital Hessian) and compares with the production
finite-difference frequencies of M153.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.environ.get("CPPGRAD_ROOT")
if ROOT is None:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import run_cpp_rohf
from cppgrad.rohf_hessian import bond_curvature

CONV = 219474.6313705
RE = {"Sr": 4.07165, "Ba": 4.28711}
FD = {"Sr": 1181.69, "Ba": 1120.72}
MASS = {"Sr": 87.62, "Ba": 137.327, "H": 1.008}
out = {}
for el in ("Sr", "Ba"):
    t0 = time.time()
    p = load_cpp_params(ROOT + "/params/%s_CPP.json" % el, el)
    mol = build_diatomic_medium(el, RE[el], basis_h="cc-pvdz")
    mf = run_cpp_rohf(mol, p, 0, [0, 1], [p["core_charge"], 1.0],
                      conv_tol=1.0e-10)
    if not mf.converged:
        raise RuntimeError("%sH SCF did not converge" % el)
    k = bond_curvature(mf)
    mass = np.array([MASS[el], MASS["H"]]) * 1822.888486209
    mu = mass[0] * mass[1] / (mass[0] + mass[1])
    omega = float(np.sqrt(k / mu) * CONV)
    rec = {
        "element": el,
        "RE_bohr": RE[el],
        "E_Ha": float(mf.e_tot),
        "k_Ha_bohr2": float(k),
        "omega_cm": omega,
        "fd_cm": FD[el],
        "delta_cm": omega - FD[el],
        "time_s": time.time() - t0,
    }
    out[el] = rec
    print("%sH  E %.10f  k %.6f  omega %.2f  FD %.2f  d %.2f  (%.1f s)"
          % (el, mf.e_tot, k, omega, FD[el], omega - FD[el],
             time.time() - t0), flush=True)

with open("bond_srh_bah.json", "w") as f:
    json.dump(out, f, indent=2)
