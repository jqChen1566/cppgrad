import os
import sys

import numpy as np
import pytest
from pyscf import gto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from cppgrad.core import (
    CART_COMPONENTS,
    _moment,
    ao_matrices,
    ao_overlap,
    batch_derivs,
    extract_basis,
    radial_j_field,
)
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf


def test_cart_components():
    assert CART_COMPONENTS[2] == [
        (2, 0, 0),
        (1, 1, 0),
        (1, 0, 1),
        (0, 2, 0),
        (0, 1, 1),
        (0, 0, 2),
    ]
    assert len(CART_COMPONENTS[3]) == 10
    assert CART_COMPONENTS[3][0] == (3, 0, 0)
    assert CART_COMPONENTS[3][-1] == (0, 0, 3)


def test_yb_overlap():
    mol = gto.M(
        atom="Yb 0 0 0; H 0 0 3.5",
        basis={"Yb": "stuttgart_rsc", "H": "sto-3g"},
        ecp={"Yb": "stuttgart_rsc"},
        spin=1,
        cart=True,
        verbose=0,
    )
    mol.build()
    basis = extract_basis(mol)
    diff = np.max(np.abs(ao_overlap(basis) - mol.intor("int1e_ovlp")))
    assert diff < 1.0e-12


def test_df_overlap():
    mol = gto.M(
        atom="Ne 0 0 0",
        basis={"Ne": [[2, [0.7, 1.3]], [3, [0.5, 1.1]]]},
        cart=True,
        verbose=0,
    )
    mol.build()
    basis = extract_basis(mol)
    diff = np.max(np.abs(ao_overlap(basis) - mol.intor("int1e_ovlp")))
    assert diff < 1.0e-12


def test_moment_recurrence():
    p = 1.0
    lam = 0.427186
    n = 1.0
    reference = {
        0.0: (2.2349583774666564, 0.6268953494575761),
        1.0: (1.4876248864165103, 0.4636387002796407),
        3.0: (0.2242755775261537, 0.0947883442277850),
    }
    for qn, (j_ref, i2_ref) in reference.items():
        qvec = jnp.array([0.0, 0.0, qn])
        derivs = batch_derivs(
            jnp.array([p]), qvec.reshape(1, 3), jnp.array([lam]), jnp.array([n]),
            "field", 4,
        )
        derivs_tuple = tuple(d[0] for d in derivs)
        assert abs(float(derivs[0][0]) - j_ref) < 1.0e-11
        assert abs(float(_moment(derivs_tuple, (2, 0, 0), p)) - i2_ref) < 1.0e-11


def test_df_field_center():
    mol = gto.M(
        atom="Ar 0 0 0; Ne 0 0 3.0",
        basis={"Ar": "sto-3g", "Ne": [[2, [1.0, 1.0]]]},
        cart=True,
        spin=0,
        verbose=0,
    )
    mol.build()
    basis = extract_basis(mol)
    geom = mol.atom_coords(unit="Bohr")
    u, _ = ao_matrices(geom, basis, 0, 1.0, 1.0e6, 1)
    ref = np.zeros((3, mol.nao, mol.nao))
    h = 1.0e-4
    for axis in range(3):
        gp = np.zeros(3)
        gp[axis] = h
        gm = np.zeros(3)
        gm[axis] = -h
        vp = np.asarray(mol.intor("int1e_grids", grids=np.array([gp])))[0]
        vm = np.asarray(mol.intor("int1e_grids", grids=np.array([gm])))[0]
        ref[axis] = (vp - vm) / (2.0 * h)
    u = np.asarray(u)
    assert np.max(np.abs(u[:, 9:15, 9:15] - ref[:, 9:15, 9:15])) < 1.0e-8
    assert np.max(np.abs(u - ref)) < 1.0e-2


def test_cah_energy():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic("Ca", 4.0)
    mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10, max_cycle=500)
    assert abs(mf.e_tot - (-1.1369268777)) < 1.0e-9


def test_q0_second_derivative():
    p = 1.0
    lam = 0.427186
    n = 1.0
    derivs = batch_derivs(
        jnp.array([p]), jnp.zeros((1, 3)), jnp.array([lam]), jnp.array([n]), "field", 7
    )
    h = 5.0e-4
    j0 = float(radial_j_field(p, jnp.zeros(3), lam, n))
    qp = jnp.array([h, 0.0, 0.0])
    qm = jnp.array([-h, 0.0, 0.0])
    jp = float(radial_j_field(p, qp, lam, n))
    jm = float(radial_j_field(p, qm, lam, n))
    fd = (jp - 2.0 * j0 + jm) / h**2
    ad = float(derivs[2][0, 0, 0])
    assert abs(ad - fd) < 1.0e-6
    assert np.all(np.isfinite(np.asarray(derivs[7])))
