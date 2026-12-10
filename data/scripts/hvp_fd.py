"""M159: finite-difference check of the CPP-aware ROHF orbital Hessian."""
import sys
import numpy as np

ROOT = "<CPPGRAD_SOURCE>"
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

p = load_cpp_params(ROOT + "/params/Ca_CPP.json", "Ca")
mol = build_diatomic("Ca", 4.0)
mf = run_cpp_rohf(mol, p, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10)
import os
if os.environ.get("NO_CPP_RESP"):
    mf._cpp_fock_response = lambda dm1: np.zeros_like(np.asarray(dm1))
newton = mf.newton()
mo, occ = mf.mo_coeff, mf.mo_occ
fock = mf.get_fock(dm=mf.make_rdm1(mo, occ))
g, hop, hdiag = newton.gen_g_hop(mo, occ, fock)
rng = np.random.default_rng(1)
x = rng.standard_normal(g.shape)
x *= 0.01 / np.linalg.norm(x)
hx = np.asarray(hop(x))
def rot_grad(xv, t):
    u = newton.update_rotate_matrix(xv * t, occ)
    mo_t = newton.rotate_mo(mo, u)
    dm_t = mf.make_rdm1(mo_t, occ)
    f_t = mf.get_fock(dm=dm_t)
    return np.asarray(newton.gen_g_hop(mo_t, occ, f_t)[0])


for t in (1.0e-3, 3.0e-4, 1.0e-4):
    gp = rot_grad(x, t)
    gm = rot_grad(-x, t)
    fd = (gp - gm) / (2.0 * t)
    print("t=%.1e dim=%s ||x||=%.3e ||hx||=%.3e max|hx-fd|=%.3e rel=%.3e"
          % (t, g.shape, np.linalg.norm(x), np.linalg.norm(hx),
             np.abs(hx - fd).max(), np.abs(hx - fd).max() / np.abs(hx).max()))
