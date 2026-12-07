"""Regression test for the multi-solution CaH 6s4p2d point at 3.80 bohr.

The S10 scan of the manuscript (CaH, 6s4p2d metal basis + cc-pVDZ hydrogen,
stuttgart_dz ECP, alpha = 3.06, rho = 1.53 bohr) converged to
-1.1819887166 Hartree at R = 3.80 bohr.  This geometry is a multi-solution
point: a level-shift-only SCF ladder can fall into a collapsed branch near
-179 Hartree, and the Newton fallback is required to reach the physical
branch.  A change to the moment/AO-matrix implementation in December 2026
made the default integral path select the collapsed branch unless the Newton
fallback is enabled; the production data were generated with the earlier
implementation and are reproduced by the current default once the fallback is
enabled (0.2.2).

The test is slow (a few minutes) and is skipped unless CPPGRAD_SLOW is set.
"""

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("CPPGRAD_SLOW"),
    reason="slow S10 regression (set CPPGRAD_SLOW=1 to run)",
)


def test_cah_6s4p2d_3p80():
    from cppgrad.params import load_cpp_params
    from cppgrad.scf import build_diatomic_medium
    from cppgrad.scf_cpp import run_cpp_rohf

    params_path = Path(__file__).resolve().parents[1] / "params" / "Ca_CPP.json"
    params = load_cpp_params(str(params_path), "Ca")
    mol = build_diatomic_medium("Ca", 3.80, basis_h="cc-pvdz")
    mf = run_cpp_rohf(
        mol,
        params,
        0,
        [0, 1],
        [params["core_charge"], 1.0],
        conv_tol=1.0e-9,
        max_cycle=300,
        newton_fallback=True,
    )
    assert mf.converged
    assert abs(mf.e_tot - (-1.1819887166)) < 1.0e-8
