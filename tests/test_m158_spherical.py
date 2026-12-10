"""M158 B6: spherical-harmonic basis support.

The CPP integrals are built in the Cartesian AO basis.  For a spherical
basis the density is transformed as P_cart = C P_sph C^T and the Fock
matrix back as F_sph = C^T F_cart C, with C = mol.cart2sph_coeff().
These tests check that energies, gradients, and SCF results are invariant
between the Cartesian and spherical representations.
"""
import os
import sys

import numpy as np
import pytest
from pyscf import gto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import run_cpp_rohf

BOND = 4.0
CORES = [0, 1]
CHARGES = [2.0, 1.0]


def _mol(cart, extra_shells=()):
    basis_ca = gto.basis.load("stuttgart_dz", "Ca") + list(extra_shells)
    return gto.M(
        atom=f"Ca 0 0 0; H 0 0 {BOND}",
        basis={"Ca": basis_ca, "H": "cc-pvdz"},
        ecp={"Ca": "stuttgart_dz"},
        unit="Bohr", spin=1, charge=0, cart=cart, verbose=0,
    )


@pytest.fixture(scope="module")
def params():
    return load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")


def _density_pair(ms, C):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((ms.nao, ms.nao))
    p_sph = x @ x.T
    p_sph *= 0.3 / np.trace(p_sph)
    return p_sph, C @ p_sph @ C.T


def test_fixed_density_matches_cartesian(params):
    mc = _mol(True, [[2, [0.2, 1.0]]])
    ms = _mol(False, [[2, [0.2, 1.0]]])
    bc, bs = extract_basis(mc), extract_basis(ms)
    assert bs.spherical and not bc.spherical
    p_sph, p_cart = _density_pair(ms, bs.cart2sph)
    geom = np.asarray(mc.atom_coords(unit="Bohr"))
    args_c = (bc, 0, params["alpha"], params["lam"], params["n_e"],
              CORES, CHARGES)
    args_s = (bs, 0, params["alpha"], params["lam"], params["n_e"],
              CORES, CHARGES)
    e_c = float(cpp_energy(geom, 0.5 * p_cart, 0.5 * p_cart, *args_c))
    e_s = float(cpp_energy(geom, 0.5 * p_sph, 0.5 * p_sph, *args_s))
    assert abs(e_c - e_s) < 1.0e-12
    g_c = np.asarray(cpp_gradient(geom, 0.5 * p_cart, 0.5 * p_cart, *args_c))
    g_s = np.asarray(cpp_gradient(geom, 0.5 * p_sph, 0.5 * p_sph, *args_s))
    assert np.max(np.abs(g_c - g_s)) < 1.0e-12


def test_scf_matches_cartesian(params):
    mc = _mol(True, [[2, [0.2, 1.0]]])
    ms = _mol(False, [[2, [0.2, 1.0]]])
    mf_c = run_cpp_rohf(mc, params, 0, CORES, CHARGES, conv_tol=1.0e-10)
    mf_s = run_cpp_rohf(ms, params, 0, CORES, CHARGES, conv_tol=1.0e-10)
    assert mf_c.converged and mf_s.converged
    # The Cartesian d shell carries one extra s-like component, so the
    # Cartesian basis is variational-lower; the two spaces are not identical.
    assert float(mf_c.e_tot) <= float(mf_s.e_tot) + 1.0e-10
    assert abs(float(mf_c.e_tot) - float(mf_s.e_tot)) < 1.0e-2


def test_scf_fock_transform(params):
    mc = _mol(True, [[2, [0.2, 1.0]]])
    ms = _mol(False, [[2, [0.2, 1.0]]])
    mf_c = run_cpp_rohf(mc, params, 0, CORES, CHARGES, conv_tol=1.0e-10)
    mf_s = run_cpp_rohf(ms, params, 0, CORES, CHARGES, conv_tol=1.0e-10)
    c2s = extract_basis(ms).cart2sph
    dm_s = np.asarray(mf_s.make_rdm1())
    if dm_s.ndim == 2:
        dm_s = np.array([dm_s * 0.5, dm_s * 0.5])
    dm_c = np.asarray([c2s @ dm_s[s] @ c2s.T for s in range(2)])
    f_cart = np.asarray(mf_c._cpp_fock(dm_c))
    f_sph = np.asarray(mf_s._cpp_fock(dm_s))
    f_ref = np.asarray([c2s.T @ f_cart[s] @ c2s for s in range(2)])
    assert np.max(np.abs(f_sph - f_ref)) < 1.0e-12


def test_fg_spherical_energy(params):
    extra = [[3, [0.4, 1.0]], [4, [0.3, 1.0]]]
    mc = _mol(True, extra)
    ms = _mol(False, extra)
    bc, bs = extract_basis(mc), extract_basis(ms)
    p_sph, p_cart = _density_pair(ms, bs.cart2sph)
    geom = np.asarray(mc.atom_coords(unit="Bohr"))
    e_c = float(cpp_energy(
        geom, 0.5 * p_cart, 0.5 * p_cart, bc, 0, params["alpha"],
        params["lam"], params["n_e"], CORES, CHARGES))
    e_s = float(cpp_energy(
        geom, 0.5 * p_sph, 0.5 * p_sph, bs, 0, params["alpha"],
        params["lam"], params["n_e"], CORES, CHARGES))
    assert abs(e_c - e_s) < 1.0e-12
