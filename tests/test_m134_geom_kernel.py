import numpy as np
import pytest

import jax
import jax.numpy as jnp

import cppgrad.core as core
from cppgrad.core import (
    CART_COMPONENTS,
    Basis,
    Shell,
    _ao_matrices_batch,
    ao_matrices,
    cpp_energy,
    cpp_gradient,
)

ALPHA = 3.06
LAM = 1.0 / (1.53 ** 2)
N_ELEC = 1.0
CORES = [0, 1]
CHARGES = [2.0, 1.0]


@pytest.fixture(autouse=True)
def small_grid():
    old_t, old_w = core.QUAD_T, core.QUAD_W
    core.set_quadrature(32, 15.0)
    yield
    core.QUAD_T, core.QUAD_W = old_t, old_w


def build_basis():
    atoms = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    shells = [
        Shell(0, 0, [4.0, 1.0], [[0.6, 0.5]]),
        Shell(0, 1, [2.0, 0.7], [[1.0, 0.4]]),
        Shell(1, 0, [1.5], [[1.0]]),
    ]
    aos = []
    for s, sh in enumerate(shells):
        for ic in range(sh.coeffs.shape[0]):
            for comp in CART_COMPONENTS[sh.l]:
                aos.append((s, ic, comp, len(aos)))
    return Basis(atoms, shells, aos)


@pytest.fixture(scope="module")
def data():
    basis = build_basis()
    geom = jnp.asarray(basis.atoms)
    nao = len(basis.aos)
    rng = np.random.default_rng(11)
    a = rng.standard_normal((nao, nao))
    dm_alpha = jnp.asarray(a @ a.T * 0.1)
    b = rng.standard_normal((nao, nao))
    dm_beta = jnp.asarray(b @ b.T * 0.1)
    return basis, geom, dm_alpha, dm_beta


def test_batch_forward_matches_reference(data):
    basis, geom, _, _ = data
    u_ref, u2_ref = ao_matrices(geom, basis, 0, ALPHA, LAM, N_ELEC)
    u_new, u2_new = _ao_matrices_batch(geom, basis, 0, ALPHA, LAM, N_ELEC)
    assert float(jnp.max(jnp.abs(u_ref - u_new))) < 1.0e-13
    assert float(jnp.max(jnp.abs(u2_ref - u2_new))) < 1.0e-13


def test_geom_gradient_matches_eager(data):
    basis, geom, dm_alpha, dm_beta = data
    args = (dm_alpha, dm_beta, basis, 0, ALPHA, LAM, N_ELEC, CORES, CHARGES)
    grad_eager = cpp_gradient(geom, *args, mode="reverse")
    grad_geom = cpp_gradient(geom, *args, kernel="geom")
    assert float(jnp.max(jnp.abs(grad_eager - grad_geom))) < 1.0e-12


def test_cached_gradient_matches_geom(data):
    basis, geom, dm_alpha, dm_beta = data
    args = (dm_alpha, dm_beta, basis, 0, ALPHA, LAM, N_ELEC, CORES, CHARGES)
    grad_geom = cpp_gradient(geom, *args, kernel="geom")
    grad_cached = cpp_gradient(geom, *args, kernel="geom", cache=True)
    assert float(jnp.max(jnp.abs(grad_geom - grad_cached))) < 1.0e-12


def test_energy_value_unchanged(data):
    basis, geom, dm_alpha, dm_beta = data
    args = (dm_alpha, dm_beta, basis, 0, ALPHA, LAM, N_ELEC, CORES, CHARGES)
    e_eager = cpp_energy(geom, *args)
    e_geom = cpp_energy(geom, *args, kernel="geom")
    assert abs(float(e_eager) - float(e_geom)) < 1.0e-14
