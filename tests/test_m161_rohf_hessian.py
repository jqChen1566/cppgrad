"""M161: ROHF analytic Hessian with the CPP.

Two blockers are recorded as expected failures:

1. PySCF 2.14 does not implement an ROHF analytic Hessian; the method is
   installed as ``invalid_method('Hessian')`` on ``scf.rohf.ROHF``.
2. The usual workaround, running the UHF Hessian on the ROHF density, is
   not equivalent to the ROHF Hessian: the UHF response relaxes the
   alpha/beta spin constraint.  On the small CaH basis the UHF Hessian
   differs from the ROHF gradient central difference by 5.4e-3
   Hartree/bohr^2 (rms 1.8e-3), far above the 1e-5 acceptance.

These tests are strict xfails: they document the current limit and will
start passing only after a true ROHF CPHF Hessian (using the soscf ROHF
orbital Hessian) is implemented.
"""
import os
import sys

import numpy as np
import pytest
from pyscf import gto, scf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _mol():
    mol = gto.M(atom="Ca 0 0 0; H 0 0 4.0",
                basis={"Ca": "stuttgart_dz", "H": "sto-3g"},
                ecp={"Ca": "stuttgart_dz"}, unit="Bohr", spin=1,
                charge=0, cart=True, verbose=0)
    mol.build()
    return mol


@pytest.mark.xfail(strict=True, raises=NotImplementedError,
                   reason="PySCF 2.14 has no ROHF analytic Hessian")
def test_rohf_hessian_method_exists():
    mol = _mol()
    mf = scf.ROHF(mol)
    mf.conv_tol = 1.0e-10
    mf.kernel()
    mf.Hessian()


@pytest.mark.xfail(strict=True,
                   reason="UHF Hessian at the ROHF density is not the ROHF Hessian")
def test_uhf_hessian_matches_rohf_gradient_fd():
    from pyscf.hessian import uhf as uhf_hess

    mol = _mol()
    mf = scf.ROHF(mol)
    mf.conv_tol = 1.0e-10
    mf.kernel()
    c = mf.mo_coeff
    occ = mf.mo_occ
    umf = scf.UHF(mol)
    umf.mo_coeff = (c.copy(), c.copy())
    umf.mo_occ = (np.asarray(occ > 0, dtype=float), np.asarray(occ == 2, dtype=float))
    hess_uhf = np.asarray(uhf_hess.Hessian(umf).kernel())
    hess_uhf = np.transpose(hess_uhf, (0, 2, 1, 3))

    base = mol.atom_coords(unit="Bohr").copy()
    natm = mol.natm
    step = 1.0e-3
    hess_fd = np.zeros((natm, 3, natm, 3))
    for i in range(natm):
        for x in range(3):
            grads = []
            for sign in (1.0, -1.0):
                mp = mol.copy()
                coords = base.copy()
                coords[i, x] += sign * step
                mp.set_geom_(coords, unit="Bohr")
                mp.build()
                m2 = scf.ROHF(mp)
                m2.conv_tol = 1.0e-10
                m2.kernel()
                grads.append(m2.nuc_grad_method().kernel())
            hess_fd[:, :, i, x] = (grads[0] - grads[1]) / (2.0 * step)

    assert np.max(np.abs(hess_uhf - hess_fd)) < 1.0e-5


@pytest.mark.xfail(strict=True,
                   reason="soscf ROHF h_op has systematic errors up to 7.9e-3 "
                          "for a few rotations (open-shell coupling)")
def test_rohf_h_op_matches_rotational_fd():
    """The CPHF base must agree with a rotational finite difference to 1e-6.

    The soscf ROHF h_op from ``gen_g_hop_rohf`` agrees with the rotational
    FD for most rotations to ~3e-7 but has systematic errors of 1e-3 to
    8e-3 for a few columns (0, 6, 12, 14 on the small CaH basis).  The
    errors are independent of the FD step (1e-4 to 1e-2), so they are a
    property of the ROHF h_op, not of the finite difference.
    """
    from cppgrad.params import load_cpp_params
    from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = build_diatomic("Ca", 4.0)
    mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0],
                      conv_tol=1.0e-10)
    newton = mf.newton()
    mo, occ = mf.mo_coeff, mf.mo_occ
    fock = mf.get_fock(dm=mf.make_rdm1(mo, occ))
    g, hop, _ = newton.gen_g_hop(mo, occ, fock)
    n = g.size
    eye = np.eye(n)
    hess = np.zeros((n, n))
    for i in range(n):
        hess[:, i] = np.asarray(hop(eye[i]))
    hess = 0.5 * (hess + hess.T)

    def rot_grad(vec, step):
        u = newton.update_rotate_matrix(vec * step, occ)
        mo_t = newton.rotate_mo(mo, u)
        dm_t = mf.make_rdm1(mo_t, occ)
        f_t = mf.get_fock(dm=dm_t)
        return np.asarray(newton.gen_g_hop(mo_t, occ, f_t)[0])

    step = 1.0e-3
    for i in (0, 6, 12, 14):
        fd = (rot_grad(eye[i], step) - rot_grad(-eye[i], step)) / (2.0 * step)
        assert np.abs(hess[:, i] - fd).max() < 1.0e-6
