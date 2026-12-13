"""Tests for the core-density projected CPP (M185)."""
import os

import numpy as np
import pytest
from pyscf import gto, scf

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis
from cppgrad.projected import core_density
from cppgrad.scf_cpp import run_cpp_rohf

AL_BASIS = [
    [0, [9.467632, 2.106000e-3, 0.0], [5.626780, -5.525000e-3, 0.0],
     [2.011750, 6.608500e-2, 0.0], [1.153557, -2.884150e-1, 0.0],
     [1.680911e-1, 6.652750e-1, 0.0], [6.127412e-2, 4.728490e-1, 1.0]],
    [1, [5.086488, -5.667000e-3, 0.0], [3.178563, 1.819200e-2, 0.0],
     [1.986886, -2.883900e-2, 0.0], [1.961017e-1, 4.918900e-1, 0.0],
     [5.681130e-2, 6.154460e-1, 1.0]],
    [2, [1.308217, 1.0]], [2, [1.832422e-1, 1.0]],
]
AL_PARAMS = {"alpha": 0.2649, "lam": 1.5324, "n_e": 1}
ZN_PARAMS = {"alpha": 2.294, "lam": 1.0 / 1.80 ** 2, "n_e": 1, "core_charge": 2.0}


def alh(r=1.60):
    mol = gto.M(atom="Al 0 0 0; H 0 0 %.10f" % r,
                basis={"Al": AL_BASIS, "H": "cc-pvdz"},
                ecp={"Al": "ccECP"}, unit="Angstrom",
                charge=0, spin=0, cart=True, verbose=0)
    mol.build()
    return mol


def znh(r=3.4):
    mol = gto.M(atom="Zn 0 0 0; H 0 0 %.10f" % r,
                basis={"Zn": "cc-pvdz-pp", "H": "cc-pvdz"},
                ecp={"Zn": "cc-pvdz-pp"}, unit="Bohr",
                charge=0, spin=1, cart=True, verbose=0)
    mol.build()
    return mol


def test_core_density_utility():
    mol = znh()
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    Dc = core_density(mol, mf.mo_coeff, 9, mo_occ=mf.mo_occ)
    assert np.allclose(Dc, Dc.T)
    assert abs(np.trace(Dc @ mol.intor("int1e_ovlp")) - 18.0) < 1e-8


def test_core_dm_zero_matches_unprojected():
    mol = alh()
    base = scf.RHF(mol)
    base.conv_tol = 1e-11
    base.verbose = 0
    base.kernel()
    dm = np.asarray(base.make_rdm1())
    dm = np.array([0.5 * dm, 0.5 * dm])
    basis = extract_basis(mol)
    geom = mol.atom_coords(unit="Bohr")
    e0 = cpp_energy(geom, dm[0], dm[1], basis, 0, AL_PARAMS["alpha"],
                    AL_PARAMS["lam"], 1, [0, 1], [3.0, 1.0])
    e1 = cpp_energy(geom, dm[0], dm[1], basis, 0, AL_PARAMS["alpha"],
                    AL_PARAMS["lam"], 1, [0, 1], [3.0, 1.0],
                    core_dm=np.zeros_like(dm[0]))
    assert abs(float(e0) - float(e1)) < 1e-14


def test_projected_gradient_matches_fd():
    mol = alh()
    base = scf.RHF(mol)
    base.conv_tol = 1e-11
    base.verbose = 0
    base.kernel()
    dm = np.asarray(base.make_rdm1())
    dm = np.array([0.5 * dm, 0.5 * dm])
    C = np.asarray(base.mo_coeff)
    Dc = 2.0 * (C[:, :1] @ C[:, :1].T)
    basis = extract_basis(mol)
    geom = mol.atom_coords(unit="Bohr")
    grad = np.asarray(cpp_gradient(
        geom, dm[0], dm[1], basis, 0, AL_PARAMS["alpha"], AL_PARAMS["lam"], 1,
        [0, 1], [3.0, 1.0], core_dm=Dc))

    def energy(r):
        m = alh(r)
        b = extract_basis(m)
        g = m.atom_coords(unit="Bohr")
        return float(cpp_energy(g, dm[0], dm[1], b, 0, AL_PARAMS["alpha"],
                                AL_PARAMS["lam"], 1, [0, 1], [3.0, 1.0],
                                core_dm=Dc))

    h = 1e-3
    fd = (energy(1.60 + h) - energy(1.60 - h)) / (2.0 * h)
    fd_bohr = fd * 0.529177210903
    assert abs(grad[1, 2] - fd_bohr) < 1e-7


@pytest.mark.skipif(os.environ.get("CPPGRAD_SLOW") != "1",
                    reason="projected ZnH SCF takes about one minute")
def test_projected_znh_energy():
    mol = znh()
    base = scf.ROHF(mol)
    base.conv_tol = 1e-10
    base.verbose = 0
    base.kernel()
    Dc = core_density(mol, base.mo_coeff, 9, mo_occ=base.mo_occ)
    mf = run_cpp_rohf(mol, ZN_PARAMS, 0, [0, 1], [2.0, 1.0],
                      conv_tol=1e-9, max_cycle=400, dm0=base.make_rdm1(),
                      core_dm=Dc)
    assert mf.converged
    assert abs(mf.e_tot - (-226.51205148305456)) < 1e-7
    assert abs(mf.scf_summary["cpp"] - (-0.044129719167549396)) < 1e-8
