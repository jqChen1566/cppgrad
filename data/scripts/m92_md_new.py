import argparse
import json
import os
import time

import numpy as np
from pyscf import gto
import pyscf.grad.rohf  # noqa: F401

from cppgrad.core import cpp_gradient
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import run_cpp_rohf

ROOT = "<CPPGRAD_PACKAGE>"
params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
MASS = np.array([40.078, 1.00794, 1.00794]) * 1822.888486209
DT = 20.670  # 0.5 fs in a.u.
R0 = 3.866597


def build(coords):
    atom = "; ".join(
        f"{s} {x:.14f} {y:.14f} {z:.14f}"
        for s, (x, y, z) in zip(("Ca", "H", "H"), coords)
    )
    mol = gto.M(
        atom=atom,
        basis={"Ca": "stuttgart_dz", "H": "sto-3g"},
        ecp={"Ca": "stuttgart_dz"},
        charge=0, spin=0, cart=True, unit="Bohr", max_memory=8000, verbose=0,
    )
    mol.build()
    return mol


def run_scf(coords, dm0):
    mol = build(coords)
    mf = run_cpp_rohf(
        mol, params, 0, [0, 1, 2], [2.0, 1.0, 1.0],
        conv_tol=1.0e-9, max_cycle=200, dm0=dm0, newton_fallback=True,
    )
    return mol, mf


def force(mol, mf):
    dm = mf.make_rdm1()
    if hasattr(dm, "ndim") and dm.ndim == 2:
        dma, dmb = dm * 0.5, dm * 0.5
    else:
        dma, dmb = dm[0], dm[1]
    geom = np.asarray(mol.atom_coords(unit="Bohr"))
    g_hf = np.asarray(mf.Gradients().grad())
    g_cpp = np.asarray(cpp_gradient(
        geom, dma, dmb, mf.basis, 0,
        params["alpha"], params["lam"], params["n_e"],
        [0, 1, 2], [2.0, 1.0, 1.0],
    ))
    return g_hf + g_cpp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--tag", default="test")
    args = parser.parse_args()
    coords = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, R0 + 0.02],
        [0.0, 0.0, -R0],
    ])
    vel = np.zeros_like(coords)
    dm0 = None
    t0 = time.time()
    mol, mf = run_scf(coords, dm0)
    g = force(mol, mf)
    e_pot = float(mf.e_tot)
    e_kin = 0.0
    print(json.dumps({"step": 0, "e_tot": e_pot + e_kin, "e_pot": e_pot,
                      "t": 0.0, "t_wall": round(time.time() - t0, 2),
                      "gmax": float(np.max(np.abs(g)))}), flush=True)
    for step in range(1, args.steps + 1):
        acc = -g / MASS[:, None]
        vel += 0.5 * DT * acc
        coords += DT * vel
        dm0 = mf.make_rdm1()
        mol, mf = run_scf(coords, dm0)
        g = force(mol, mf)
        acc = -g / MASS[:, None]
        vel += 0.5 * DT * acc
        e_pot = float(mf.e_tot)
        e_kin = 0.5 * float(np.sum(MASS[:, None] * vel * vel))
        print(json.dumps({
            "step": step,
            "t_ps": step * DT * 2.4188843265857e-5,
            "e_tot": e_pot + e_kin,
            "e_pot": e_pot,
            "e_kin": e_kin,
            "t_wall": round(time.time() - t0, 2),
            "gmax": float(np.max(np.abs(g))),
        }), flush=True)


if __name__ == "__main__":
    main()
