"""M162: exact ROHF+CPP orbital Hessian from the JAX energy functional.

The energy functional reproduces the SCF energy and its gradient vanishes
at convergence; the Hessian is positive definite at the converged small
CaH solution and agrees with a finite difference of the AD gradient.
"""
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.rohf_hessian import energy_functional, orbital_hessian
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf


@pytest.fixture(scope="module")
def data():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic("Ca", 4.0)
    mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0],
                      conv_tol=1.0e-10)
    return mf


def test_energy_matches_scf(data):
    mf = data
    energy, pairs = energy_functional(mf)
    e0 = float(energy(jnp.zeros(len(pairs))))
    assert abs(e0 - float(mf.e_tot)) < 1.0e-10


def test_gradient_vanishes(data):
    mf = data
    _, grad, _ = orbital_hessian(mf)
    assert np.abs(grad).max() < 1.0e-5


def test_hessian_positive(data):
    mf = data
    hess, _, _ = orbital_hessian(mf)
    ev = np.linalg.eigvalsh(hess)
    assert ev.min() > 0.0


def test_hessian_matches_ad_fd(data):
    mf = data
    hess, _, pairs = orbital_hessian(mf)
    nmo = mf.mo_coeff.shape[1]
    errs = []
    for k in (0, 1, 2):
        x = np.zeros((nmo, nmo))
        i, a = pairs[k]
        x[a, i] = 1.0e-4
        x[i, a] = -1.0e-4
        mo_p = mf.mo_coeff @ np.asarray(expm(jnp.asarray(x)))
        mo_m = mf.mo_coeff @ np.asarray(expm(jnp.asarray(-x)))
        gp = np.asarray(jax.grad(energy_functional(mf, mo=mo_p)[0])(
            jnp.zeros(len(pairs))))
        gm = np.asarray(jax.grad(energy_functional(mf, mo=mo_m)[0])(
            jnp.zeros(len(pairs))))
        fd = (gp - gm) / 2.0e-4
        errs.append(np.abs(hess[:, k] - fd).max())
    assert max(errs) < 1.0e-6


@pytest.mark.skipif(
    not os.environ.get("CPPGRAD_SLOW"),
    reason="nuclear Hessian scan (set CPPGRAD_SLOW=1 to run)")
def test_nuclear_hessian_frequency(data):
    from cppgrad.rohf_hessian import nuclear_hessian
    mf = data
    hess = nuclear_hessian(mf)
    mass = np.array([40.078, 1.008]) * 1822.888486209
    ndof = hess.shape[0]
    hm = np.zeros((ndof, ndof))
    for a in range(ndof):
        for b in range(ndof):
            hm[a, b] = hess[a, b] / np.sqrt(mass[a // 3] * mass[b // 3])
    ev = np.linalg.eigvalsh(hm)
    omega = np.sqrt(np.clip(ev.max(), 0.0, None)) * 219474.6313705
    assert abs(omega - 1303.71) < 1.0


@pytest.mark.skipif(
    not os.environ.get("CPPGRAD_SLOW"),
    reason="6s4p2d bond frequency (set CPPGRAD_SLOW=1 to run)")
def test_6s4p2d_bond_frequency():
    from cppgrad.rohf_hessian import bond_curvature
    from cppgrad.scf import build_diatomic_medium
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic_medium("Ca", 3.78733, basis_h="cc-pvdz")
    mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0],
                      conv_tol=1.0e-10)
    k = bond_curvature(mf)
    mass = np.array([40.078, 1.008]) * 1822.888486209
    mu = mass[0] * mass[1] / (mass[0] + mass[1])
    omega = np.sqrt(k / mu) * 219474.6313705
    assert abs(omega - 1291.04) < 0.5
