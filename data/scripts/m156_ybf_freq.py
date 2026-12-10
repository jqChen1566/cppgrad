"""M156 D2 fallback: harmonic frequency from CPP-SCF energies at R, R+-h."""
import json, sys
import numpy as np
from pyscf import scf
sys.path.insert(0, "<CPPGRAD_PACKAGE>")
from m156_ybf import build, P, CHARGES
from cppgrad.scf_cpp import run_cpp_rohf

HARTREE_TO_CM = 219474.6313705
AMU = 1822.888486209
MASS = {"Yb": 173.045, "F": 18.998403}


def energy(R):
    mol = build(R)
    base = scf.ROHF(mol)
    base.conv_tol = 1.0e-9
    base.max_cycle = 200
    base.verbose = 0
    base.kernel()
    mf = run_cpp_rohf(mol, P, 0, [0, 1], CHARGES, conv_tol=1.0e-10,
                      max_cycle=100, dm0=base.make_rdm1(), verbose=0)
    return float(mf.e_tot), bool(mf.converged), int(mf.cycles)


R = float(sys.argv[1])
h = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0e-3
e0, c0, n0 = energy(R)
ep, cp, np_ = energy(R + h)
em, cm, nm = energy(R - h)
k = (ep - 2.0 * e0 + em) / h ** 2
mu = MASS["Yb"] * MASS["F"] / (MASS["Yb"] + MASS["F"]) * AMU
omega = HARTREE_TO_CM * np.sqrt(max(k, 0.0) / mu)
print(json.dumps({"R": R, "h": h, "E0": e0, "Ep": ep, "Em": em,
                  "k": k, "omega_cm": float(omega),
                  "conv": [c0, cp, cm], "cycles": [n0, np_, nm]}), flush=True)
