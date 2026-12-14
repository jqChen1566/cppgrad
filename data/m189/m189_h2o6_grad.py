"""Timing of the chunked CPP gradient for Ca(H2O)6^2+ (19 atoms, 132 AO).

The geometry and the measured wall-clock times are in ``geometry.json`` and
``m189_h2o6_timing.json``.  Run with the repository root on ``PYTHONPATH``:

    CPPGRAD_DATA=data/m189 python data/m189/m189_h2o6_grad.py
"""
import json
import os
import time

import numpy as np

from pyscf import gto, scf
import pyscf.grad.rohf

from cppgrad.params import load_cpp_params
from cppgrad.scf import medium_basis
from cppgrad.scf_cpp import CPP_ROHF
import cppgrad.scf_cpp as _sc
from cppgrad.chunked import ao_matrices_chunked
from cppgrad.chunked_grad import cpp_gradient_chunked

_sc.ao_matrices = ao_matrices_chunked

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("CPPGRAD_DATA", HERE)
ROOT = os.path.dirname(os.path.dirname(HERE))


def build():
    with open(os.path.join(DATA, "geometry.json")) as fh:
        geo = json.load(fh)
    atom = "; ".join("%s %.16f %.16f %.16f" % (s, x, y, z)
                     for s, (x, y, z) in zip(geo["symbols"], geo["coords_bohr"]))
    mol = gto.M(atom=atom,
                basis={"Ca": medium_basis("Ca"), "O": "cc-pvdz", "H": "sto-3g"},
                ecp={"Ca": "stuttgart_dz"}, unit="Bohr", charge=2, spin=0,
                cart=True, verbose=0)
    mol.build()
    cores = list(range(mol.natm))
    charges = [{"Ca": 2.0, "O": 8.0, "H": 1.0}[s] for s in geo["symbols"]]
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    return mol, params, cores, charges


def main():
    mol, params, cores, charges = build()
    print("nao", mol.nao, flush=True)
    base = scf.RHF(mol)
    base.conv_tol = 1e-9
    base.max_cycle = 100
    base.verbose = 0
    base.kernel()
    print("RHF", base.e_tot, base.cycles, flush=True)

    mf = CPP_ROHF(mol, params, 0, cores, charges)
    mf.conv_tol = 1e-8
    mf.max_cycle = 1
    mf.verbose = 0
    ovlp = mol.intor("int1e_ovlp")
    hcore = mf.get_hcore()
    dm = np.asarray(base.make_rdm1())
    beta = 0.2
    previous = None
    start = time.perf_counter()
    for cycle in range(1, 301):
        vhf = mf.get_veff(mol, dm)
        fock = mf.get_fock(h1e=hcore, s1e=ovlp, vhf=vhf, dm=dm)
        energy, coeff = mf.eig(fock, ovlp)
        occ = mf.get_occ(energy, coeff)
        dm_new = np.asarray(mf.make_rdm1(coeff, occ))
        e_tot = float(mf.energy_tot(dm_new))
        ddm = float(np.linalg.norm(dm_new - dm))
        de = abs(e_tot - previous) if previous is not None else 0.0
        if cycle % 5 == 0 or cycle < 5:
            print("it", cycle, "E", e_tot, "dE", de, "ddm", ddm, flush=True)
        if previous is not None and de < 1e-7 and ddm < 1e-5:
            t_scf = time.perf_counter() - start
            print("CONVERGED", cycle, e_tot, "t", t_scf, flush=True)
            break
        previous = e_tot
        dm = (1.0 - beta) * dm + beta * dm_new
    else:
        raise SystemExit("SCF did not converge")

    mf.mo_coeff = coeff
    mf.mo_occ = occ
    mf.mo_energy = energy
    mf.e_tot = e_tot
    mf.converged = True
    dm2 = np.asarray(mf.make_rdm1())
    if dm2.ndim == 2:
        dma, dmb = 0.5 * dm2, 0.5 * dm2
    else:
        dma, dmb = dm2

    def total_grad():
        base_grad = np.asarray(mf.Gradients().grad())
        cpp_grad = np.asarray(cpp_gradient_chunked(
            mf.mol.atom_coords(unit="Bohr"), dma, dmb, mf.basis, 0,
            params["alpha"], params["lam"], params["n_e"], cores, charges,
            params.get("delta_c"), params.get("n_c")))
        return base_grad + cpp_grad

    tic = time.perf_counter()
    grad = total_grad()
    t_cold = time.perf_counter() - tic
    tic = time.perf_counter()
    total_grad()
    t_warm = time.perf_counter() - tic
    print("T_GRAD_COLD", t_cold, "T_GRAD_WARM", t_warm,
          "gnorm", float(np.linalg.norm(grad)), flush=True)
    result = {"E": e_tot, "t_scf": t_scf, "t_grad_cold": t_cold,
              "t_grad_warm": t_warm, "gnorm": float(np.linalg.norm(grad)),
              "n_ao": mol.nao, "n_u": 51}
    with open(os.path.join(DATA, "m189_h2o6_timing.json"), "w") as fh:
        json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
