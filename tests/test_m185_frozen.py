"""Slow test for the frozen-core projected CPP (M185)."""
import os

import numpy as np
import pytest
from pyscf import gto, scf

from cppgrad.frozen import FrozenCoreCPP_ROHF
from cppgrad.projected import core_density

PARAMS = {"alpha": 2.294, "lam": 1.0 / 1.80 ** 2, "n_e": 1, "core_charge": 2.0}


@pytest.mark.skipif(os.environ.get("CPPGRAD_SLOW") != "1",
                    reason="frozen-core ZnH SCF takes about one minute")
def test_frozen_core_znh():
    mol = gto.M(atom="Zn 0 0 0; H 0 0 3.4",
                basis={"Zn": "cc-pvdz-pp", "H": "cc-pvdz"},
                ecp={"Zn": "cc-pvdz-pp"}, unit="Bohr",
                charge=0, spin=1, cart=True, verbose=0)
    mol.build()
    ref = scf.ROHF(mol)
    ref.conv_tol = 1e-10
    ref.verbose = 0
    ref.kernel()
    Cc = np.asarray(ref.mo_coeff)[:, :9]
    Dc = core_density(mol, ref.mo_coeff, 9, mo_occ=ref.mo_occ)
    eps = np.asarray(ref.mo_energy)[:9]
    mf = FrozenCoreCPP_ROHF(mol, PARAMS, Cc, ref.mo_coeff, ref.mo_occ,
                            0, [0, 1], [2.0, 1.0], core_dm=Dc,
                            core_energies=eps)
    mf.conv_tol = 1e-7
    mf.conv_tol_grad = 1e10
    mf.max_cycle = 80
    mf.verbose = 0
    mf.diis = False
    mf.level_shift = 0.0
    mf.kernel(dm0=ref.make_rdm1())
    assert mf.converged
    assert abs(mf.e_tot - (-226.51116558545058)) < 2e-6
    assert abs(mf.scf_summary["cpp"] - (-0.04239183957974181)) < 1e-7
    assert np.abs(np.asarray(mf.mo_coeff)[:, :9] - Cc).max() < 1e-10
