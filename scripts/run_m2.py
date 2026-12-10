import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from pyscf import scf
import pyscf.grad.rohf

from cppgrad.core import cpp_gradient
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEMS = {
    "Ca": ("Ca_CPP.json", 4.0),
    "Sr": ("Sr_CPP.json", 4.2),
    "Ba": ("Ba_CPP.json", 4.5),
}


def load_params(symbol, delta_c=None, n_c=None, alpha=None):
    params = load_cpp_params(os.path.join(ROOT, "params", SYSTEMS[symbol][0]), symbol)
    params["delta_c"] = delta_c
    params["n_c"] = n_c
    if alpha is not None:
        params["alpha"] = alpha
    return params


def run_once(symbol, bond, params, dm0=None):
    mol = build_diatomic(symbol, bond)
    mf = run_cpp_rohf(
        mol, params, 0, [0, 1], [2.0, 1.0],
        conv_tol=1.0e-10, max_cycle=200, dm0=dm0,
    )
    dm = np.asarray(mf.make_rdm1())
    geo = mol.atom_coords(unit="Bohr")
    grad_hf = mf.Gradients().grad()
    grad_cpp = np.asarray(cpp_gradient(
        geo, dm[0], dm[1], mf.basis, 0, params["alpha"], params["lam"], params["n_e"],
        [0, 1], [2.0, 1.0], params.get("delta_c"), params.get("n_c"),
    ))
    return {
        "mol": mol,
        "mf": mf,
        "dm": dm,
        "e_tot": float(mf.e_tot),
        "e_cpp": float(mf._cpp_energy(dm)),
        "cycles": int(mf.cycles),
        "grad_hf": np.asarray(grad_hf),
        "grad_cpp": grad_cpp,
        "grad_total": np.asarray(grad_hf) + grad_cpp,
    }


def cpp_diagnostics(mf, dm):
    u, u2, fcore = mf._cpp_data()
    ptot = dm[0] + dm[1]
    tr_u = np.einsum("mn,xnm->x", ptot, u)
    field = fcore - tr_u
    tr_u2 = np.einsum("mn,nm->", ptot, u2)
    ex = 0.0
    for s in range(2):
        for x in range(3):
            ex += np.trace(dm[s] @ u[x] @ dm[s] @ u[x])
    return field, tr_u, fcore, tr_u2, ex


def fd_total(symbol, bond, params, dm0, step):
    values = {}
    for sign in (1, -1):
        mol = build_diatomic(symbol, bond + sign * step)
        mf = run_cpp_rohf(
            mol, params, 0, [0, 1], [2.0, 1.0],
            conv_tol=1.0e-10, max_cycle=200, dm0=dm0,
        )
        values[sign] = float(mf.e_tot)
    return (values[1] - values[-1]) / (2.0 * step)


def plain_rohf(symbol, bond):
    mol = build_diatomic(symbol, bond)
    mf = scf.ROHF(mol)
    mf.conv_tol = 1.0e-12
    mf.max_cycle = 200
    mf.kernel()
    return mf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", default="Ca,Sr,Ba")
    parser.add_argument("--step", type=float, default=2.0e-3)
    parser.add_argument("--skip-fd", action="store_true")
    args = parser.parse_args()
    symbols = [s.strip() for s in args.systems.split(",") if s.strip()]
    for symbol in symbols:
        bond = SYSTEMS[symbol][1]
        params = load_params(symbol)
        ref = run_once(symbol, bond, params)
        print(f"=== {symbol}H  bond={bond} bohr ===")
        print("e_tot", ref["e_tot"])
        print("e_cpp", ref["e_cpp"])
        print("cycles", ref["cycles"])
        print("grad_hf", ref["grad_hf"].tolist())
        print("grad_cpp", ref["grad_cpp"].tolist())
        print("grad_total", ref["grad_total"].tolist())
        field, tr_u, fcore, tr_u2, ex = cpp_diagnostics(ref["mf"], ref["dm"])
        print("field", field.tolist())
        print("tr_u", tr_u.tolist())
        print("fcore", fcore.tolist())
        print("tr_u2", float(tr_u2))
        print("exchange_sum", float(ex))
        if not args.skip_fd:
            fd = fd_total(symbol, bond, params, ref["dm"], args.step)
            ana = float(ref["grad_total"][1, 2])
            print("fd_dE_dR", fd)
            print("analytic_H_z", ana)
            print("fd_dev", abs(fd - ana))
        # alpha = 0
        p0 = load_params(symbol, alpha=0.0)
        zero = run_once(symbol, bond, p0)
        mf0 = plain_rohf(symbol, bond)
        g0 = mf0.Gradients().grad()
        print("alpha0_e_tot", zero["e_tot"])
        print("plain_e_tot", float(mf0.e_tot))
        print("alpha0_e_diff", abs(zero["e_tot"] - float(mf0.e_tot)))
        print("alpha0_grad_diff", float(np.max(np.abs(zero["grad_total"] - np.asarray(g0)))))
        # Stuttgart-Koeln core cutoff variant
        pc = load_params(symbol, delta_c=0.5 * params["lam"], n_c=2)
        cut = run_once(symbol, bond, pc)
        print("cutoff_e_tot", cut["e_tot"])
        print("cutoff_e_cpp", cut["e_cpp"])
        print("cutoff_delta_e", cut["e_tot"] - ref["e_tot"])
        print("cutoff_delta_grad", float(np.max(np.abs(cut["grad_total"] - ref["grad_total"]))))
        print("cutoff_cycles", cut["cycles"])


if __name__ == "__main__":
    main()
