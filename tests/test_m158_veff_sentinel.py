"""M158 B5: get_veff dm_last/vhf_last sentinel regression test.

The override must behave identically whether the caller omits the sentinel,
passes None (PySCF >=2.14 convention), or passes 0 (PySCF <=2.13 convention).
The base class always sees its own default because the sentinel is omitted.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf, run_cpp_uks

BOND = 4.0
CORES = [0, 1]
CHARGES = [2.0, 1.0]


@pytest.fixture(scope="module")
def calcs():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic("Ca", BOND)
    mf_r = run_cpp_rohf(mol, params, 0, CORES, CHARGES, conv_tol=1.0e-10)
    mf_u = run_cpp_uks(mol, params, xc="PBE", cpp_center=0,
                       core_indices=CORES, charges=CHARGES,
                       conv_tol=1.0e-10)
    return mol, mf_r, mf_u


def _max_diff(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


@pytest.mark.parametrize("kind", ["rohf", "uks"])
def test_sentinel_variants_match_default(calcs, kind):
    mol, mf_r, mf_u = calcs
    mf = mf_r if kind == "rohf" else mf_u
    dm = mf.make_rdm1()
    v_default = mf.get_veff(mol, dm)
    v_none = mf.get_veff(mol, dm, dm_last=None, vhf_last=None)
    v_zero = mf.get_veff(mol, dm, dm_last=0, vhf_last=0)
    assert _max_diff(v_default, v_none) < 1.0e-12
    assert _max_diff(v_default, v_zero) < 1.0e-12


@pytest.mark.parametrize("kind", ["rohf", "uks"])
def test_real_previous_density_is_forwarded(calcs, kind):
    mol, mf_r, mf_u = calcs
    mf = mf_r if kind == "rohf" else mf_u
    dm = mf.make_rdm1()
    v = mf.get_veff(mol, dm, dm_last=dm, vhf_last=0)
    assert np.all(np.isfinite(np.asarray(v)))
