import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_m2


@pytest.fixture(scope="module")
def cah():
    params = run_m2.load_params("Ca")
    return params, run_m2.run_once("Ca", 4.0, params)


def test_cah_cpp_scf(cah):
    _, res = cah
    assert res["mf"].converged
    assert res["cycles"] < 50
    assert abs(res["e_cpp"] - (-0.0210195252)) < 1.0e-6


def test_cah_gradient_fd(cah):
    params, res = cah
    fd = run_m2.fd_total("Ca", 4.0, params, res["dm"], 2.0e-3)
    assert abs(fd - float(res["grad_total"][1, 2])) < 1.0e-6


def test_alpha_zero(cah):
    _, res = cah
    p0 = run_m2.load_params("Ca", alpha=0.0)
    zero = run_m2.run_once("Ca", 4.0, p0)
    mf0 = run_m2.plain_rohf("Ca", 4.0)
    g0 = np.asarray(mf0.Gradients().grad())
    assert abs(zero["e_tot"] - float(mf0.e_tot)) < 1.0e-10
    assert np.max(np.abs(zero["grad_total"] - g0)) < 1.0e-8


def test_cutoff_variant(cah):
    params, res = cah
    pc = run_m2.load_params("Ca", delta_c=0.5 * params["lam"], n_c=2)
    cut = run_m2.run_once("Ca", 4.0, pc)
    assert cut["mf"].converged
    assert abs(cut["e_tot"] - res["e_tot"]) > 1.0e-5


@pytest.mark.parametrize("symbol,bond", [("Sr", 4.2), ("Ba", 4.5)])
def test_other_systems(symbol, bond):
    params = run_m2.load_params(symbol)
    res = run_m2.run_once(symbol, bond, params)
    assert res["mf"].converged
    assert res["cycles"] < 50
    fd = run_m2.fd_total(symbol, bond, params, res["dm"], 2.0e-3)
    assert abs(fd - float(res["grad_total"][1, 2])) < 1.0e-6
