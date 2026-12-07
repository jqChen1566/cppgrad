"""Validation tests for the DFT (UKS/ROKS) CPP route.

The tests run on the small stuttgart_dz / sto-3g CaH basis.  Heavy 6s4p2d
checks live in scripts/m20_dft_validate.py and scripts/m20_dft_scan.py.

Ordering matters: the known pseudo-solution appears when an SCF runs after a
JAX geometry derivative in the same process.  Every SCF in the gradient test
is therefore completed before the first total_gradient call.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax
import jax.numpy as jnp
from pyscf import dft
from pyscf.scf import rohf as rohf_mod

from cppgrad.contract import (
    base_dft_energy,
    fixed_density_dft_components,
    fixed_density_dft_energy,
    total_gradient,
)
from cppgrad.core import cpp_energy, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf import run_rohf
from cppgrad.scf_cpp import (
    CPP_ROHF,
    CPP_ROKS,
    CPP_UKS,
    build_diatomic,
    run_cpp_rohf,
    run_cpp_roks,
    run_cpp_uks,
)

BOND = 4.0
CORES = [0, 1]
CHARGES = [2.0, 1.0]
FUNCTIONALS = ["PBE", "B3LYP", "TPSSh", "wB97M-V"]
CLASSES = [("UKS", False, run_cpp_uks), ("ROKS", True, run_cpp_roks)]


@pytest.fixture(scope="module")
def data():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic("Ca", BOND)
    _, _, dm_alpha, dm_beta = run_rohf(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, BOND]])
    )
    dm = np.array([dm_alpha, dm_beta])
    return params, mol, np.asarray(dm)


def _cpp_classes(mol, params, xc="PBE"):
    return [
        CPP_ROHF(mol, params, 0, CORES, CHARGES),
        CPP_UKS(mol, params, 0, CORES, CHARGES, xc=xc),
        CPP_ROKS(mol, params, 0, CORES, CHARGES, xc=xc),
    ]


def test_cpp_energy_and_fock_match_core(data):
    """SCF-level CPP energy/Fock must equal the independent core implementation."""
    params, mol, dm = data
    basis = extract_basis(mol)
    geom = mol.atom_coords(unit="Bohr")
    args = (jnp.asarray(geom), jnp.asarray(dm[0]), jnp.asarray(dm[1]), basis, 0,
            params["alpha"], params["lam"], params["n_e"], CORES, CHARGES)

    def energy(pa, pb):
        return cpp_energy(args[0], pa, pb, basis, 0, params["alpha"],
                          params["lam"], params["n_e"], CORES, CHARGES)

    e_ref = float(energy(args[1], args[2]))
    grad_a, grad_b = jax.grad(energy, argnums=(0, 1))(args[1], args[2])
    f_ref = np.array([grad_a, grad_b])

    for mf in _cpp_classes(mol, params):
        assert abs(mf._cpp_energy(dm) - e_ref) < 1.0e-12
        assert np.max(np.abs(mf._cpp_fock(dm) - f_ref)) < 1.0e-12


def test_cpp_same_density_across_scf_classes(data):
    """The CPP energy/Fock are identical for the same density in all classes."""
    params, mol, dm = data
    classes = _cpp_classes(mol, params)
    e0 = classes[0]._cpp_energy(dm)
    f0 = classes[0]._cpp_fock(dm)
    for mf in classes[1:]:
        assert abs(mf._cpp_energy(dm) - e0) < 1.0e-14
        assert np.max(np.abs(mf._cpp_fock(dm) - f0)) < 1.0e-14


def test_get_veff_adds_cpp_fock(data):
    """get_veff - base get_veff equals the CPP Fock for all three SCF classes."""
    params, mol, dm = data
    bases = [
        rohf_mod.ROHF(mol),
        dft.UKS(mol, xc="PBE"),
        dft.ROKS(mol, xc="PBE"),
    ]
    for mf, base in zip(_cpp_classes(mol, params), bases):
        vhf = np.asarray(mf.get_veff(mol, dm))
        vbase = np.asarray(base.get_veff(mol, dm))
        # UKS grid block ordering can differ by ~1e-8 between objects.
        assert np.max(np.abs((vhf - vbase) - mf._cpp_fock(dm))) < 1.0e-7


def test_fixed_density_components(data):
    """Components of the fixed-density DFT+CPP energy and Fock are consistent."""
    params, mol, dm = data
    for xc in FUNCTIONALS:
        for _, restricted, _ in CLASSES:
            comp = fixed_density_dft_components(
                mol, dm, params, xc=xc, restricted=restricted,
                cpp_center=0, core_indices=CORES, charges=CHARGES,
            )
            assert abs(comp["e_tot"]
                       - (comp["e_base"] + comp["e_cpp"] + comp["e_nuc"])) < 1.0e-12
            assert np.max(np.abs(
                comp["f_total"] - (comp["f_base"] + comp["f_cpp"]))) < 1.0e-12
            assert np.max(np.abs(
                comp["f_base"] - (comp["h1e"] + comp["vhf_base"]))) < 1.0e-12


def test_density_directional_derivative(data):
    """dE/dlambda along dm -> (1+lambda) dm equals Tr[(h + vhf + F_cpp) dm]."""
    params, mol, dm = data
    step = 1.0e-5
    for xc in FUNCTIONALS:
        for _, restricted, _ in CLASSES:
            comp = fixed_density_dft_components(
                mol, dm, params, xc=xc, restricted=restricted,
                cpp_center=0, core_indices=CORES, charges=CHARGES,
            )
            expected = sum(np.einsum("ij,ji->", comp["f_total"][s], dm[s])
                           for s in range(2))
            energies = []
            for sign in (1.0, -1.0):
                scaled = dm * (1.0 + sign * step)
                energies.append(fixed_density_dft_energy(
                    mol, scaled, params, xc=xc, restricted=restricted,
                    cpp_center=0, core_indices=CORES, charges=CHARGES,
                ))
            fd = (energies[0] - energies[1]) / (2.0 * step)
            assert abs(fd - expected) < 1.0e-7


def test_scf_energy_decomposition(data):
    """At the CPP-SCF density, E_tot = E_base + E_cpp + E_nuc."""
    params, mol, _ = data
    for xc in FUNCTIONALS:
        for _, restricted, runner in CLASSES:
            mf = runner(mol, params, xc=xc, cpp_center=0, core_indices=CORES,
                        charges=CHARGES, conv_tol=1.0e-10, max_cycle=400)
            dm = np.asarray(mf.make_rdm1())
            comp = fixed_density_dft_components(
                mol, dm, params, xc=xc, restricted=restricted,
                cpp_center=0, core_indices=CORES, charges=CHARGES,
            )
            assert abs(float(mf.e_tot) - comp["e_tot"]) < 1.0e-9


def test_alpha_zero_matches_plain_dft(data):
    """alpha = 0 reproduces the CPP-free UKS/ROKS functional exactly.

    The fixed-density check is the strict one: at the plain-DFT density and
    with the same h1e/vhf, the CPP class with alpha = 0 must give the plain
    electronic energy to machine precision.  The SCF-level comparison is
    limited by the convergence noise of two independent SCF runs
    (conv_tol = 1e-10): measured differences reach 2.2e-8 Hartree for
    B3LYP/UKS, because PySCF stores the energy of the pre-update density and
    the two runs follow different DIIS paths.  The 1e-6 tolerance therefore
    checks that no CPP contribution survives at alpha = 0, not the SCF path.
    """
    params, mol, _ = data
    zero = dict(params)
    zero["alpha"] = 0.0
    for xc in FUNCTIONALS:
        for class_name, restricted, runner in CLASSES:
            mf = runner(mol, zero, xc=xc, cpp_center=0, core_indices=CORES,
                        charges=CHARGES, conv_tol=1.0e-10, max_cycle=400)
            plain = (dft.ROKS(mol, xc=xc) if restricted
                     else dft.UKS(mol, xc=xc))
            plain.conv_tol = 1.0e-10
            plain.max_cycle = 400
            plain.kernel()
            dm_plain = np.asarray(plain.make_rdm1())
            h1e = plain.get_hcore()
            vhf_plain = plain.get_veff(mol, dm_plain)
            e_plain, _ = plain.energy_elec(dm_plain, h1e, vhf_plain)
            e_cpp0, _ = mf.energy_elec(dm_plain, h1e, vhf_plain)
            assert abs(float(e_cpp0) - float(e_plain)) < 1.0e-10, (
                xc, class_name, float(e_cpp0), float(e_plain))
            assert abs(float(mf.e_tot) - float(plain.e_tot)) < 1.0e-6, (
                xc, class_name, float(mf.e_tot), float(plain.e_tot))


def test_gradients_against_fd_all_functionals(data):
    """Analytic UKS/ROKS gradients vs central differences for four functionals.

    All SCFs are run first; the JAX CPP gradients are called only afterwards.
    """
    params, mol, _ = data
    cases = []
    for xc in FUNCTIONALS:
        for class_name, restricted, runner in CLASSES:
            mf = runner(mol, params, xc=xc, cpp_center=0, core_indices=CORES,
                        charges=CHARGES, conv_tol=1.0e-10, max_cycle=400)
            dm = np.asarray(mf.make_rdm1())
            step = 2.0e-3
            energies = []
            for sign in (1.0, -1.0):
                trial = build_diatomic("Ca", BOND + sign * step)
                mf_t = runner(trial, params, xc=xc, cpp_center=0,
                              core_indices=CORES, charges=CHARGES,
                              conv_tol=1.0e-10, max_cycle=400, dm0=dm)
                energies.append(float(mf_t.e_tot))
            cases.append({
                "xc": xc,
                "class": class_name,
                "mf": mf,
                "grad_fd": (energies[0] - energies[1]) / (2.0 * step),
            })

    for case in cases:
        grad = np.asarray(total_gradient(case["mf"], params, 0, CORES, CHARGES))
        dev = float(grad[1, 2]) - case["grad_fd"]
        assert abs(dev) < 5.0e-6, (case["xc"], case["class"], dev)
