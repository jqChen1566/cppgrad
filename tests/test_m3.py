import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from cppgrad.optimize import harmonic_frequency, optimize_bond
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic


@pytest.fixture(scope="module")
def cah():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    solution, history = optimize_bond("Ca", params, build_diatomic, 4.0, 4.1)
    return params, solution, history


def test_cah_geometry(cah):
    _, solution, _ = cah
    assert solution.converged
    assert 3.5 < solution.root < 4.2


def test_cah_frequency(cah):
    params, solution, _ = cah
    freq = harmonic_frequency("Ca", solution.root, params, build_diatomic)
    assert abs(freq["gradient"]) < 1.0e-6
    assert freq["force_constant"] > 0.0
    assert 1000.0 < freq["frequency_cm"] < 1800.0


def test_cpp_effect_on_bond(cah):
    params, solution, _ = cah
    p0 = dict(params)
    p0["alpha"] = 0.0
    solution0, _ = optimize_bond("Ca", p0, build_diatomic, 4.0, 4.1)
    assert solution0.converged
    assert abs(solution.root - solution0.root) > 1.0e-4


def test_cutoff_variant_converges(cah):
    params, _, _ = cah
    pc = dict(params)
    pc["delta_c"] = 0.5 * params["lam"]
    pc["n_c"] = 2
    solution, _ = optimize_bond("Ca", pc, build_diatomic, 4.0, 4.1)
    assert solution.converged
