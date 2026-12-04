import numpy as np
from scipy.optimize import root_scalar

from cppgrad.contract import total_gradient
from cppgrad.scf_cpp import run_cpp_rohf

ATOMIC_MASS = {"Ca": 40.078, "Sr": 87.62, "Ba": 137.327, "H": 1.00794}
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_CM = 219474.6313705
AMU_TO_ELECTRON = 1822.888486209


def reduced_mass(symbol):
    metal = ATOMIC_MASS[symbol]
    hydrogen = ATOMIC_MASS["H"]
    return metal * hydrogen / (metal + hydrogen)


def gradient_at(symbol, bond, params, builder, dm_store=None, conv_tol=1.0e-10):
    mol = builder(symbol, bond)
    dm0 = None if dm_store is None else dm_store.get("dm")
    mf = run_cpp_rohf(
        mol, params, 0, [0, 1], [2.0, 1.0],
        conv_tol=conv_tol, max_cycle=500, dm0=dm0,
    )
    dm = np.asarray(mf.make_rdm1())
    if dm_store is not None:
        dm_store["dm"] = dm
    grad = total_gradient(mf, params)
    return float(mf.e_tot), float(grad[1, 2]), mf


def optimize_bond(symbol, params, builder, x0, x1, xtol=1.0e-4):
    store = {}
    history = []

    def objective(bond):
        energy, grad, mf = gradient_at(symbol, bond, params, builder, store)
        history.append((float(bond), energy, grad, int(mf.cycles)))
        return grad

    solution = root_scalar(objective, x0=x0, x1=x1, method="secant", xtol=xtol)
    return solution, history


def harmonic_frequency(symbol, bond, params, builder, step=5.0e-3, conv_tol=1.0e-10):
    store = {}
    energy, grad0, _ = gradient_at(symbol, bond, params, builder, store, conv_tol=conv_tol)
    _, grad_plus, _ = gradient_at(symbol, bond + step, params, builder, store, conv_tol=conv_tol)
    _, grad_minus, _ = gradient_at(symbol, bond - step, params, builder, store, conv_tol=conv_tol)
    force_constant = (grad_plus - grad_minus) / (2.0 * step)
    mu_electron = reduced_mass(symbol) * AMU_TO_ELECTRON
    wavenumber = HARTREE_TO_CM * np.sqrt(force_constant / mu_electron)
    return {
        "energy": energy,
        "gradient": grad0,
        "force_constant": float(force_constant),
        "frequency_cm": float(wavenumber),
    }
