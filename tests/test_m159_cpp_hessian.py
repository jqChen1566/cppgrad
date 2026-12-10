"""M159: CPP density response for the ROHF orbital Hessian.

``CPP_ROHF.gen_response`` adds the density derivative of the CPP Fock
(alpha * [-Tr(dm1 u) u + sum_x u_x dm1_s u_x]) to the UHF/ROHF response
used by PySCF's second-order solver.  The tests check the response kernel
against finite differences of the CPP Fock and the S10 3.80 point that
requires the Newton fallback.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

SLOW = pytest.mark.skipif(
    not os.environ.get("CPPGRAD_SLOW"),
    reason="slow Newton/Hessian check (set CPPGRAD_SLOW=1 to run)",
)


@pytest.fixture(scope="module")
def params():
    return load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")


def test_cpp_fock_response_matches_fd(params):
    mol = build_diatomic("Ca", 4.0)
    mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0],
                      conv_tol=1.0e-10)
    dm = np.asarray(mf.make_rdm1())
    rng = np.random.default_rng(7)
    x = rng.standard_normal(dm.shape)
    ddm = x + x.transpose(0, 2, 1)
    ddm *= 1.0e-2
    fd = np.asarray(mf._cpp_fock(dm + ddm)) - np.asarray(mf._cpp_fock(dm))
    resp = np.asarray(mf._cpp_fock_response(ddm))
    assert np.max(np.abs(fd - resp)) < 1.0e-12


@SLOW
def test_newton_3p80_production_branch(params):
    mol = build_diatomic_medium("Ca", 3.80, basis_h="cc-pvdz")
    mf = run_cpp_rohf(mol, params, 0, [0, 1],
                      [params["core_charge"], 1.0])
    assert mf.converged
    assert abs(float(mf.e_tot) - (-1.1819887166)) < 1.0e-8


@SLOW
def test_hessian_positive_definite_3p80(params):
    mol = build_diatomic_medium("Ca", 3.80, basis_h="cc-pvdz")
    mf = run_cpp_rohf(mol, params, 0, [0, 1],
                      [params["core_charge"], 1.0])
    newton = mf.newton()
    fock = mf.get_fock(dm=mf.make_rdm1(mf.mo_coeff, mf.mo_occ))
    g, hop, _ = newton.gen_g_hop(mf.mo_coeff, mf.mo_occ, fock)
    n = g.size
    hess = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1.0
        hess[:, i] = np.asarray(hop(e))
    ev = np.linalg.eigvalsh(0.5 * (hess + hess.T))
    assert ev.min() > 0.0
