"""M158 A3: independent FD checks for the g-shell (l=4) gradient.

CaH, stuttgart_dz + one g shell (0.1466), H sto-3g, nao=24, fixed density.
The gradient is evaluated with the legacy eager forward path
(kernel='eager', mode='forward'); the default geom kernel is checked
separately by the package tests.
"""
import json
import resource
import sys
import time

import numpy as np
from pyscf import gto

sys.path.insert(0, "<CPPGRAD_PACKAGE>")

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis

G1 = 0.1466
GEOM_CA = 3.78733
CPP_CA = {"alpha": 3.06, "lam": 1.0 / 1.53 ** 2, "n": 1}


def build():
    basis_ca = gto.basis.load("stuttgart_dz", "Ca") + [[4, [G1, 1.0]]]
    mol = gto.M(
        atom=f"Ca 0 0 0; H 0 0 {GEOM_CA:.16f}",
        basis={"Ca": basis_ca, "H": "sto-3g"},
        ecp={"Ca": "stuttgart_dz"},
        unit="Bohr",
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


def fixed_density(nao, seed=7):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal((nao, 2))
    pmat = c @ c.T
    pmat /= np.trace(pmat) / 3.0
    return 0.5 * pmat, 0.5 * pmat


def energy(geom, dma, dmb, basis):
    return float(cpp_energy(
        geom, dma, dmb, basis, 0, CPP_CA["alpha"], CPP_CA["lam"],
        CPP_CA["n"], [0, 1], [2.0, 1.0], kernel="eager",
    ))


def fd2(geom, dma, dmb, basis, step, coords):
    out = np.zeros_like(geom)
    for i, j in coords:
        plus = geom.copy(); plus[i, j] += step
        minus = geom.copy(); minus[i, j] -= step
        out[i, j] = (energy(plus, dma, dmb, basis) -
                     energy(minus, dma, dmb, basis)) / (2.0 * step)
    return out


def fd5_radial(geom, dma, dmb, basis, step):
    """Five-point central difference for the two z (radial) components."""
    out = {}
    for ia, name in ((0, "Ca"), (1, "H")):
        vals = []
        for k in (-2, -1, 1, 2):
            g = geom.copy(); g[ia, 2] += k * step
            vals.append(energy(g, dma, dmb, basis))
        em2, em1, ep1, ep2 = vals
        out[name] = (em2 - 8.0 * em1 + 8.0 * ep1 - ep2) / (12.0 * step)
    return out


def main():
    mol = build()
    basis = extract_basis(mol)
    geom = np.asarray(mol.atom_coords(unit="Bohr"))
    dma, dmb = fixed_density(mol.nao)

    t0 = time.perf_counter()
    grad = np.asarray(cpp_gradient(
        geom, dma, dmb, basis, 0, CPP_CA["alpha"], CPP_CA["lam"],
        CPP_CA["n"], [0, 1], [2.0, 1.0], mode="forward", kernel="eager",
    ))
    t_cold = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 ** 2

    t0 = time.perf_counter()
    grad2 = np.asarray(cpp_gradient(
        geom, dma, dmb, basis, 0, CPP_CA["alpha"], CPP_CA["lam"],
        CPP_CA["n"], [0, 1], [2.0, 1.0], mode="forward", kernel="eager",
    ))
    t_warm = time.perf_counter() - t0

    out = {
        "system": "CaH", "basis": "stuttgart_dz+g(0.1466), H sto-3g",
        "nao": int(mol.nao), "t_cold_s": round(t_cold, 3),
        "t_warm_s": round(t_warm, 3), "peak_rss_gb": round(rss, 3),
        "grad_ca_z": float(grad[0, 2]), "grad_h_z": float(grad[1, 2]),
        "translation_sum": float(grad[0, 2] + grad[1, 2]),
        "warm_max_abs_diff": float(np.max(np.abs(grad - grad2))),
        "fd": {},
        "fd5_radial": {},
    }
    coords = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for step in (1e-3, 5e-4, 2e-4, 1e-4, 5e-5):
        t1 = time.perf_counter()
        fd = fd2(geom, dma, dmb, basis, step, coords)
        out["fd"][f"{step:.0e}"] = {
            "max_abs_diff": float(np.max(np.abs(grad - fd))),
            "ca_z_diff": float(grad[0, 2] - fd[0, 2]),
            "h_z_diff": float(grad[1, 2] - fd[1, 2]),
            "t_s": round(time.perf_counter() - t1, 3),
        }
    for step in (1e-3, 5e-4):
        f5 = fd5_radial(geom, dma, dmb, basis, step)
        out["fd5_radial"][f"{step:.0e}"] = {
            "ca_z_diff": float(grad[0, 2] - f5["Ca"]),
            "h_z_diff": float(grad[1, 2] - f5["H"]),
        }
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
