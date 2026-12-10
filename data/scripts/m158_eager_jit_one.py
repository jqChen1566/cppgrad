"""M158 B7: one integral path per process, carry scan 4.00 -> 3.80 bohr."""
import json
import sys

import numpy as np

sys.path.insert(0, "<CPPGRAD_PACKAGE>")

from cppgrad.core import ao_matrices, ao_matrices_jit, core_field, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import run_cpp_rohf

PATH = sys.argv[1]
R_LIST = (4.00, 3.95, 3.90, 3.85, 3.80)
CORES = [0, 1]
CHARGES = [2.0, 1.0]


def main():
    params = load_cpp_params("<CPPGRAD_PACKAGE>/params/Ca_CPP.json", "Ca")
    dm = None
    for R in R_LIST:
        mol = build_diatomic_medium("Ca", R)
        basis = extract_basis(mol)
        geom = np.asarray(mol.atom_coords(unit="Bohr"))
        if PATH == "eager":
            u, u2 = ao_matrices(geom, basis, 0, params["alpha"],
                                params["lam"], params["n_e"])
        else:
            u, u2 = ao_matrices_jit(geom, basis, 0, params["alpha"],
                                    params["lam"], params["n_e"])
        fcore = core_field(geom, 0, CORES, CHARGES)
        row = {"path": PATH, "R": R}
        try:
            mf = run_cpp_rohf(mol, params, 0, CORES, CHARGES,
                              conv_tol=1.0e-10, max_cycle=200,
                              dm0=dm, cpp_data=(u, u2, fcore))
            row.update({"E": float(mf.e_tot), "cycles": int(mf.cycles),
                        "conv": bool(mf.converged),
                        "occ": np.round(np.asarray(mf.mo_occ), 6).tolist()})
            dm = mf.make_rdm1()
        except Exception as exc:
            row.update({"E": None, "conv": False, "error": repr(exc)})
            dm = None
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
