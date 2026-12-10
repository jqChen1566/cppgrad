"""M159: ROHF orbital Hessian eigenvalues at CaH 6s4p2d 3.80, with/without CPP response."""
import os
import sys
import numpy as np

ROOT = "<CPPGRAD_SOURCE>"
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import run_cpp_rohf

p = load_cpp_params(ROOT + "/params/Ca_CPP.json", "Ca")
mol = build_diatomic_medium("Ca", 3.80, basis_h="cc-pvdz")
mf = run_cpp_rohf(mol, p, 0, [0, 1], [p["core_charge"], 1.0])
print("SCF converged", bool(mf.converged), "E", float(mf.e_tot))
if os.environ.get("NO_CPP_RESP"):
    mf._cpp_fock_response = lambda dm1: np.zeros_like(np.asarray(dm1))
newton = mf.newton()
mo, occ = mf.mo_coeff, mf.mo_occ
fock = mf.get_fock(dm=mf.make_rdm1(mo, occ))
g, hop, hdiag = newton.gen_g_hop(mo, occ, fock)
n = g.size
H = np.zeros((n, n))
for i in range(n):
    e = np.zeros(n); e[i] = 1.0
    H[:, i] = np.asarray(hop(e))
sym = 0.5 * (H + H.T)
ev = np.linalg.eigvalsh(sym)
print("dim", n, "min eig %.6e  max eig %.6e  n_neg %d"
      % (ev.min(), ev.max(), int(np.sum(ev < 0))))
