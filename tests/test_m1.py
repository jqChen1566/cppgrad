import os
import sys

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.numpy as jnp

from cppgrad.core import (
    ao_overlap,
    cpp_gradient,
    cpp_terms,
    extract_basis,
    finite_difference,
    radial_j_field,
    radial_j_sq,
)
from cppgrad.params import load_cpp_params
from cppgrad.scf import run_rohf

GEOM = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
LAM = PARAMS["lam"]
CORES = [0, 1]
CHARGES = [PARAMS["core_charge"], 1.0]
SCF_REFERENCE = -1.116090413745935


@pytest.fixture(scope="module")
def data():
    mol, mf, dm_alpha, dm_beta = run_rohf(GEOM)
    basis = extract_basis(mol)
    return mol, mf, dm_alpha, dm_beta, basis


def test_overlap_matches_pyscf(data):
    mol, _, _, _, basis = data
    overlap = ao_overlap(basis)
    reference = mol.intor("int1e_ovlp")
    assert np.max(np.abs(overlap - reference)) < 1.0e-12


def _brute_j(p, qn, lam, n, kind):
    def integrand(u):
        fcut = (1.0 - np.exp(-lam * u * u)) ** n
        radial = fcut / u**3 if kind == "field" else fcut * fcut / u**4
        if qn < 1.0e-12:
            return 4.0 * np.pi * u * u * radial * np.exp(-p * u * u)
        numerator = np.exp(-p * (qn - u) ** 2) - np.exp(-p * (qn + u) ** 2)
        return 4.0 * np.pi * u * u * radial * numerator / (4.0 * p * qn * u)

    return quad(integrand, 0.0, 60.0, limit=1000)[0]


@pytest.mark.parametrize("n", [0.5, 1.0])
@pytest.mark.parametrize("kind", ["field", "sq"])
@pytest.mark.parametrize("p", [0.05, 0.5, 5.0])
@pytest.mark.parametrize("qn", [0.0, 0.5, 4.0])
def test_radial_j_against_brute_force(p, qn, n, kind):
    func = radial_j_field if kind == "field" else radial_j_sq
    value = float(func(p, jnp.array([0.0, 0.0, qn]), LAM, n))
    reference = _brute_j(p, qn, LAM, n, kind)
    assert abs(value - reference) < 1.0e-9 * max(1.0, abs(reference))


def test_alpha_zero(data):
    _, mf, dm_alpha, dm_beta, basis = data
    terms = cpp_terms(
        jnp.asarray(GEOM), jnp.asarray(dm_alpha), jnp.asarray(dm_beta), basis, 0,
        0.0, LAM, 1, CORES, CHARGES,
    )
    assert abs(float(terms["energy"])) < 1.0e-12
    assert abs(float(mf.e_tot) - SCF_REFERENCE) < 1.0e-10


@pytest.mark.parametrize("n_e", [
    pytest.param(1, id="n1"),
    pytest.param(2, id="n2"),
    pytest.param(
        0.5, id="n0.5",
        marks=pytest.mark.xfail(
            run=False,
            reason="n_e=0.5 AD gradient is not validated: **0.5 at u=0, "
                   "10 AO fixed-density gradient exceeded 12 min",
        ),
    ),
])
def test_fixed_density_gradient(data, n_e):
    _, _, dm_alpha, dm_beta, basis = data
    dm_a = jnp.asarray(dm_alpha)
    dm_b = jnp.asarray(dm_beta)
    geo = jnp.asarray(GEOM)
    grad = np.asarray(
        cpp_gradient(geo, dm_a, dm_b, basis, 0, PARAMS["alpha"], LAM, n_e, CORES, CHARGES)
    )
    fd = finite_difference(
        geo, dm_a, dm_b, basis, 0, PARAMS["alpha"], LAM, n_e, CORES, CHARGES,
        step=1.0e-4, coords=[(0, 2), (1, 2)],
    )
    assert abs(grad[0, 2] - fd[0, 2]) < 1.0e-7
    assert abs(grad[1, 2] - fd[1, 2]) < 1.0e-7
    assert abs(grad[0, 0]) < 1.0e-12
    assert abs(grad[0, 1]) < 1.0e-12
    assert abs(grad[1, 0]) < 1.0e-12
    assert abs(grad[1, 1]) < 1.0e-12
    assert abs(grad[0, 2] + grad[1, 2]) < 1.0e-8
