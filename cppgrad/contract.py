import numpy as np
from pyscf import scf
import pyscf.grad.rohf

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis


def total_gradient(mf, params, cpp_center=0, core_indices=(0, 1), charges=(2.0, 1.0)):
    dm = np.asarray(mf.make_rdm1())
    geom = mf.mol.atom_coords(unit="Bohr")
    grad_hf = np.asarray(mf.Gradients().grad())
    grad_cpp = np.asarray(cpp_gradient(
        geom, dm[0], dm[1], mf.basis, cpp_center,
        params["alpha"], params["lam"], params["n_e"],
        list(core_indices), list(charges),
        params.get("delta_c"), params.get("n_c"),
    ))
    return grad_hf + grad_cpp


def pulay_term(mf):
    grad = mf.Gradients()
    dme0 = grad.make_rdm1e(mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    dme0_sf = np.asarray(dme0[0]) + np.asarray(dme0[1])
    s1 = -mf.mol.intor("int1e_ipovlp", comp=3)
    aoslices = mf.mol.aoslice_by_atom()
    out = np.zeros((mf.mol.natm, 3))
    for ia in range(mf.mol.natm):
        _, _, p0, p1 = aoslices[ia]
        out[ia] = -2.0 * np.einsum("xij,ij->x", s1[:, p0:p1], dme0_sf[p0:p1])
    return out


def fixed_density_total_energy(mol, dm, params, cpp_center=0,
                               core_indices=(0, 1), charges=(2.0, 1.0)):
    dm = np.asarray(dm)
    h1e = scf.hf.get_hcore(mol)
    vhf = scf.uhf.get_veff(mol, dm)
    e1 = np.einsum("ij,ji->", h1e, dm[0] + dm[1])
    e2 = 0.5 * (
        np.einsum("ij,ji->", dm[0], vhf[0])
        + np.einsum("ij,ji->", dm[1], vhf[1])
    )
    e_nuc = mol.energy_nuc()
    geom = mol.atom_coords(unit="Bohr")
    basis = extract_basis(mol)
    e_cpp = float(cpp_energy(
        geom, dm[0], dm[1], basis, cpp_center,
        params["alpha"], params["lam"], params["n_e"],
        list(core_indices), list(charges),
        params.get("delta_c"), params.get("n_c"),
    ))
    return float(e1 + e2 + e_nuc + e_cpp)


def fd_fixed_density(symbol, bond, dm, params, step, builder):
    values = {}
    for sign in (1, -1):
        mol = builder(symbol, bond + sign * step)
        values[sign] = fixed_density_total_energy(mol, dm, params)
    return (values[1] - values[-1]) / (2.0 * step)


def rotate_geometry(geom, axis=0):
    geom = np.asarray(geom, dtype=np.float64)
    angle = 0.5 * np.pi
    c, s = np.cos(angle), np.sin(angle)
    if axis == 0:
        rot = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    elif axis == 1:
        rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    else:
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return geom @ rot.T
