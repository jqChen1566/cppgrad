"""Tests for the chunked CPP gradient (M189)."""
import numpy as np
from pyscf import gto, scf

from cppgrad.chunked_grad import cpp_gradient_chunked
from cppgrad.core import cpp_energy, extract_basis


def cah(r=4.0):
    mol = gto.M(atom="Ca 0 0 0; H 0 0 %.10f" % r,
                basis={"Ca": "stuttgart_dz", "H": "sto-3g"},
                ecp={"Ca": "stuttgart_dz"}, unit="Bohr",
                charge=0, spin=1, cart=True, verbose=0)
    mol.build()
    return mol


def test_chunked_gradient_against_energy_fd():
    mol = cah()
    mf = scf.ROHF(mol)
    mf.conv_tol = 1e-10
    mf.verbose = 0
    mf.kernel()
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 2:
        dm = np.array([0.5 * dm, 0.5 * dm])
    basis = extract_basis(mol)
    geom = mol.atom_coords(unit="Bohr")
    args = (0, 3.06, 1.0 / 1.53 ** 2, 1, [0, 1], [2.0, 1.0])

    grad = np.asarray(cpp_gradient_chunked(geom, dm[0], dm[1], basis, *args))
    step = 1e-4
    fd = np.zeros_like(geom)
    for a in range(mol.natm):
        for c in range(3):
            gp = geom.copy()
            gm = geom.copy()
            gp[a, c] += step
            gm[a, c] -= step
            ep = float(cpp_energy(gp, dm[0], dm[1], basis, *args,
                                  kernel="eager"))
            em = float(cpp_energy(gm, dm[0], dm[1], basis, *args,
                                  kernel="eager"))
            fd[a, c] = (ep - em) / (2.0 * step)
    assert np.abs(grad - fd).max() < 1e-7
