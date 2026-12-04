import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_m2
from cppgrad.contract import (
    fd_fixed_density,
    fixed_density_total_energy,
    pulay_term,
    rotate_geometry,
    total_gradient,
)
from cppgrad.scf_cpp import (
    build_diatomic,
    build_diatomic_custom,
    build_from_geometry,
    run_cpp_rohf,
)

BOND = 4.0
CORES = [0, 1]
CHARGES = [2.0, 1.0]


@pytest.fixture(scope="module")
def cah():
    params = run_m2.load_params("Ca")
    return params, run_m2.run_once("Ca", BOND, params)


def test_fd01_fixed_density_skeleton(cah):
    params, res = cah
    mf = res["mf"]
    mol_ref = build_diatomic("Ca", BOND)
    e_fixed = fixed_density_total_energy(mol_ref, res["dm"], params)
    assert abs(e_fixed - float(res["e_tot"])) < 1.0e-8
    grad_skel = total_gradient(mf, params) - pulay_term(mf)
    fd = fd_fixed_density("Ca", BOND, res["dm"], params, 1.0e-4, build_diatomic)
    assert abs(grad_skel[1, 2] - fd) < 1.0e-7
    assert abs(grad_skel[0, 2] + fd) < 1.0e-7


def test_fd02_zero_model(cah):
    params, _ = cah
    p0 = run_m2.load_params("Ca", alpha=0.0)
    zero = run_m2.run_once("Ca", BOND, p0)
    mf0 = run_m2.plain_rohf("Ca", BOND)
    g0 = np.asarray(mf0.Gradients().grad())
    assert abs(zero["e_tot"] - float(mf0.e_tot)) < 1.0e-10
    assert np.max(np.abs(zero["grad_total"] - g0)) < 1.0e-8


def test_fd03_total_gradient(cah):
    params, res = cah
    fd = run_m2.fd_total("Ca", BOND, params, res["dm"], 2.0e-3)
    assert abs(fd - float(res["grad_total"][1, 2])) < 1.0e-6
    mf0 = run_m2.plain_rohf("Ca", BOND)
    g0 = np.asarray(mf0.Gradients().grad())
    e_plus = float(run_m2.plain_rohf("Ca", BOND + 2.0e-3).e_tot)
    e_minus = float(run_m2.plain_rohf("Ca", BOND - 2.0e-3).e_tot)
    fd0 = (e_plus - e_minus) / 4.0e-3
    assert abs(fd0 - float(g0[1, 2])) < 1.0e-6


def test_fd06_translation_rotation(cah):
    params, res = cah
    dm0 = res["dm"]
    geom = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, BOND]])
    e0 = float(res["e_tot"])
    g0 = np.asarray(res["grad_total"])

    shift = np.array([1.0, -0.5, 0.3])
    mol_t = build_from_geometry("Ca", geom + shift)
    mf_t = run_cpp_rohf(
        mol_t, params, 0, CORES, CHARGES, conv_tol=1.0e-10, max_cycle=500, dm0=dm0
    )
    e_t = float(mf_t.e_tot)
    g_t = total_gradient(mf_t, params)
    assert abs(e_t - e0) < 1.0e-10
    assert np.max(np.abs(g_t - g0)) < 1.0e-9

    rot_geom = rotate_geometry(geom, axis=0)
    mol_r = build_from_geometry("Ca", rot_geom)
    mf_r = run_cpp_rohf(
        mol_r, params, 0, CORES, CHARGES, conv_tol=1.0e-10, max_cycle=500
    )
    e_r = float(mf_r.e_tot)
    g_r = total_gradient(mf_r, params)
    c, s = 0.0, 1.0
    rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    g0_rot = g0 @ rot.T
    assert abs(e_r - e0) < 1.0e-10
    assert np.max(np.abs(g_r - g0_rot)) < 1.0e-9


def test_fd07_convergence(cah):
    params, _ = cah

    def deviation(tol):
        mol = build_diatomic("Ca", BOND)
        mf = run_cpp_rohf(mol, params, 0, CORES, CHARGES, conv_tol=tol, max_cycle=500)
        dm = np.asarray(mf.make_rdm1())
        grad = total_gradient(mf, params)
        e_plus = float(run_cpp_rohf(
            build_diatomic("Ca", BOND + 2.0e-3), params, 0, CORES, CHARGES,
            conv_tol=tol, max_cycle=500, dm0=dm,
        ).e_tot)
        e_minus = float(run_cpp_rohf(
            build_diatomic("Ca", BOND - 2.0e-3), params, 0, CORES, CHARGES,
            conv_tol=tol, max_cycle=500, dm0=dm,
        ).e_tot)
        fd = (e_plus - e_minus) / 4.0e-3
        return abs(fd - float(grad[1, 2]))

    dev8 = deviation(1.0e-8)
    dev10 = deviation(1.0e-10)
    print("FD-07 deviations", dev8, dev10)
    assert dev10 < 1.0e-6
    assert dev10 <= dev8 * 1.5


def test_fd04_pulay_diffuse(cah):
    params, _ = cah
    ca_s = [3.0, 1.0, 0.3, 0.1, 0.05, 0.025, 0.012]
    ca_p = [1.0, 0.3, 0.1, 0.03, 0.015]
    basis = [[0, [e, 1.0]] for e in ca_s] + [[1, [e, 1.0]] for e in ca_p]
    builder = lambda sym, bond: build_diatomic_custom(sym, bond, basis, "cc-pvdz")
    mol = builder("Ca", BOND)
    mf = run_cpp_rohf(mol, params, 0, CORES, CHARGES, conv_tol=1.0e-10, max_cycle=500)
    dm = np.asarray(mf.make_rdm1())

    def e_total(bond):
        trial = builder("Ca", bond)
        trial_mf = run_cpp_rohf(
            trial, params, 0, CORES, CHARGES, conv_tol=1.0e-10, max_cycle=500, dm0=dm
        )
        return float(trial_mf.e_tot)

    step = 1.0e-3
    fd_total = (e_total(BOND + step) - e_total(BOND - step)) / (2.0 * step)

    grad_total = total_gradient(mf, params)
    pulay = pulay_term(mf)
    grad_skel = grad_total - pulay
    fd_skel = fd_fixed_density("Ca", BOND, dm, params, 1.0e-4, builder)
    fd_pulay = fd_total - fd_skel
    assert abs(grad_skel[1, 2] - fd_skel) < 1.0e-7
    assert abs(pulay[1, 2] - fd_pulay) < 1.0e-7
