"""Minimal reproducibility example for the CaH 6s4p2d/cc-pVDZ benchmark.

Reproduces the total energy at R = 4.00 bohr reported in Table S10 of the
Supporting Information and prints the analytic CPP gradient (H z component).

Run from the repository root (or pass CPPGRAD_ROOT pointing to the source
tree):
  python examples/minimal_repro.py
"""
import json
import os
import sys

ROOT = os.environ.get(
    "CPPGRAD_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from cppgrad.contract import total_gradient  # noqa: E402
from cppgrad.params import load_cpp_params  # noqa: E402
from cppgrad.scf import build_diatomic_medium  # noqa: E402
from cppgrad.scf_cpp import run_cpp_rohf  # noqa: E402

params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
mol = build_diatomic_medium("Ca", 4.0, basis_h="cc-pvdz")
mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0],
                  conv_tol=1.0e-10, max_cycle=500)
grad = np.asarray(total_gradient(mf, params))
result = {
    "system": "CaH 6s4p2d/cc-pVDZ, R=4.00 bohr",
    "nao": int(mol.nao),
    "E_total_Ha": float(mf.e_tot),
    "E_cpp_Ha": float(mf.scf_summary["cpp"]),
    "gradient_H_z_Ha_bohr": float(grad[1, 2]),
    "cycles": int(mf.cycles),
    "reference_energy_Ha": -1.1807239237,
    "delta_energy_vs_reference_Ha": float(mf.e_tot) - (-1.1807239237),
}
print(json.dumps(result, indent=2))
