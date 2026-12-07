import os
import sys

import numpy as np
import pytest
from pyscf import gto, scf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.core import cpp_gradient, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import CPP_ROHF

PARAMS = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
CORES = [0, 1]
CHARGES = [2.0, 2.0]
GEOM = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])


def build_mol():
    mol = gto.M(
        atom="Ca 0 0 0; Ca 0 0 4.0",
        basis={"Ca": "stuttgart_dz"},
        ecp={"Ca": "stuttgart_dz"},
        spin=0,
        charge=0,
        unit="Bohr",
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


@pytest.fixture(scope="module")
def data():
    mol = build_mol()
    mf = scf.RHF(mol)
    mf.conv_tol = 1.0e-10
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel()
    assert mf.converged
    dm = np.asarray(mf.make_rdm1())
    return mol, dm, extract_basis(mol)


def test_energy_and_fock_are_center_sums(data):
    mol, dm, _ = data
    multi = CPP_ROHF(mol, PARAMS, centers=[0, 1],
                     core_indices=CORES, charges=CHARGES)
    single0 = CPP_ROHF(mol, PARAMS, cpp_center=0,
                       core_indices=CORES, charges=CHARGES)
    single1 = CPP_ROHF(mol, PARAMS, cpp_center=1,
                       core_indices=CORES, charges=CHARGES)
    e_multi = float(multi._cpp_energy(dm))
    e_sum = float(single0._cpp_energy(dm) + single1._cpp_energy(dm))
    assert abs(e_multi - e_sum) < 1.0e-14
    f_multi = np.asarray(multi._cpp_fock(dm))
    f_sum = (np.asarray(single0._cpp_fock(dm))
             + np.asarray(single1._cpp_fock(dm)))
    assert np.max(np.abs(f_multi - f_sum)) < 1.0e-14


def test_gradient_is_center_sum(data):
    mol, dm, basis = data
    dm_a = dm * 0.5
    dm_b = dm * 0.5
    geom = mol.atom_coords(unit="Bohr")
    g_multi = np.zeros_like(geom)
    for center in (0, 1):
        g_multi += np.asarray(cpp_gradient(
            geom, dm_a, dm_b, basis, center,
            PARAMS["alpha"], PARAMS["lam"], PARAMS["n_e"],
            CORES, CHARGES,
            PARAMS.get("delta_c"), PARAMS.get("n_c"),
        ))
    g_sum = np.zeros_like(geom)
    for center in (0, 1):
        g_sum += np.asarray(cpp_gradient(
            geom, dm_a, dm_b, basis, center,
            PARAMS["alpha"], PARAMS["lam"], PARAMS["n_e"],
            CORES, CHARGES,
            PARAMS.get("delta_c"), PARAMS.get("n_c"),
        ))
    assert np.max(np.abs(g_multi - g_sum)) < 1.0e-14
