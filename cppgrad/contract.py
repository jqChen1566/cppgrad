import numpy as np
from pyscf import scf
import pyscf.grad.rohf

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis


def _params_per_center(params, ncenters):
    if isinstance(params, (list, tuple)):
        plist = list(params)
    else:
        plist = [params] * ncenters
    if len(plist) != ncenters:
        raise ValueError("params and centers must have the same length")
    return plist


def total_gradient(mf, params, cpp_center=0, core_indices=None, charges=None,
                   centers=None, cache=False, core_dm=None):
    dm = (mf._as_spin_dm(mf.make_rdm1())
          if hasattr(mf, "_as_spin_dm") else np.asarray(mf.make_rdm1()))
    geom = mf.mol.atom_coords(unit="Bohr")
    if centers is None:
        centers = list(getattr(mf, "centers", [cpp_center]))
    if core_indices is None:
        core_indices = getattr(mf, "core_indices", (0, 1))
    if charges is None:
        charges = getattr(mf, "charges", (2.0, 1.0))
    if core_dm is None:
        core_dm = getattr(mf, "core_dm", None)
    plist = _params_per_center(params, len(centers))
    grad_hf = np.asarray(mf.Gradients().grad())
    grad_cpp = np.zeros_like(np.asarray(geom))
    for center, p in zip(centers, plist):
        grad_cpp += np.asarray(cpp_gradient(
            geom, dm[0], dm[1], mf.basis, center,
            p["alpha"], p["lam"], p["n_e"],
            list(core_indices), list(charges),
            p.get("delta_c"), p.get("n_c"), cache=cache, core_dm=core_dm,
        ))
    return grad_hf + grad_cpp


def _cpp_energy_centers(geom, dm, basis, params, centers, core_indices,
                        charges):
    plist = _params_per_center(params, len(centers))
    total = 0.0
    for center, p in zip(centers, plist):
        total += float(cpp_energy(
            geom, dm[0], dm[1], basis, center,
            p["alpha"], p["lam"], p["n_e"],
            list(core_indices), list(charges),
            p.get("delta_c"), p.get("n_c"),
        ))
    return total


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


def base_dft_energy(mol, dm, xc="PBE", restricted=True):
    """Electronic energy of the CPP-free DFT functional at a fixed density."""
    from pyscf import dft
    mf = dft.ROKS(mol, xc=xc) if restricted else dft.UKS(mol, xc=xc)
    dm = np.asarray(dm)
    h1e = mf.get_hcore()
    vhf = mf.get_veff(mol, dm)
    e_base, _ = mf.energy_elec(dm, h1e, vhf)
    return float(e_base)


def base_dft_fock(mol, dm, xc="PBE", restricted=True):
    """CPP-free DFT core Hamiltonian and effective potential at fixed density.

    Returns ``(h1e, vhf, fock)`` with ``fock = h1e + vhf`` broadcast over the
    two spin blocks.  ``vhf`` keeps the PySCF tags (ecoul, exc, vj, vk), which
    are needed by the DFT energy routines.
    """
    from pyscf import dft
    mf = dft.ROKS(mol, xc=xc) if restricted else dft.UKS(mol, xc=xc)
    dm = np.asarray(dm)
    h1e = mf.get_hcore()
    vhf = mf.get_veff(mol, dm)
    return h1e, vhf, h1e + np.asarray(vhf)


def fixed_density_dft_components(mol, dm, params, xc="PBE", restricted=True,
                                 cpp_center=0, core_indices=(0, 1),
                                 charges=(2.0, 1.0), cpp_data=None,
                                 centers=None):
    """All fixed-density energy and Fock pieces for a DFT base plus CPP.

    The base functional and the CPP term are evaluated at the same density.
    ``f_total = h1e + vhf_base + f_cpp`` is the Fock matrix whose contraction
    with ``dm`` gives the derivative of the total electronic energy with
    respect to a density scaling.  ``cpp_data`` may carry precomputed
    ``(u, u2, fcore)`` integrals for the current geometry.
    """
    from cppgrad.scf_cpp import CPP_ROKS, CPP_UKS

    dm = np.asarray(dm)
    h1e, vhf, f_base = base_dft_fock(mol, dm, xc=xc, restricted=restricted)
    e_base, _ = _base_dft_energy_from_vhf(mol, dm, h1e, vhf, xc=xc,
                                          restricted=restricted)

    cls = CPP_ROKS if restricted else CPP_UKS
    cpp_mf = cls(mol, params, cpp_center, list(core_indices), list(charges),
                 xc=xc, centers=centers)
    if cpp_data is not None:
        cpp_mf._set_cpp_data(*cpp_data)
    f_cpp = np.asarray(cpp_mf._cpp_fock(dm))
    e_cpp = float(cpp_mf._cpp_energy(dm))
    e_nuc = float(mol.energy_nuc())
    return {
        "e_base": float(e_base),
        "e_cpp": e_cpp,
        "e_elec": float(e_base) + e_cpp,
        "e_nuc": e_nuc,
        "e_tot": float(e_base) + e_cpp + e_nuc,
        "h1e": h1e,
        "vhf_base": np.asarray(vhf),
        "f_base": f_base,
        "f_cpp": f_cpp,
        "f_total": f_base + f_cpp,
    }


def fixed_density_dft_fock(mol, dm, params, xc="PBE", restricted=True,
                           cpp_center=0, core_indices=(0, 1),
                           charges=(2.0, 1.0), cpp_data=None, centers=None):
    """Total fixed-density Fock matrix (base DFT plus CPP)."""
    return fixed_density_dft_components(
        mol, dm, params, xc=xc, restricted=restricted,
        cpp_center=cpp_center, core_indices=core_indices, charges=charges,
        cpp_data=cpp_data, centers=centers,
    )["f_total"]


def _base_dft_energy_from_vhf(mol, dm, h1e, vhf, xc="PBE", restricted=True):
    from pyscf import dft
    mf = dft.ROKS(mol, xc=xc) if restricted else dft.UKS(mol, xc=xc)
    return mf.energy_elec(np.asarray(dm), h1e, vhf)


def fixed_density_dft_energy(mol, dm, params, xc="PBE", restricted=True, cpp_center=0,
                             core_indices=(0, 1), charges=(2.0, 1.0),
                             centers=None):
    """Total fixed-density energy for a DFT base plus the CPP functional."""
    dm = np.asarray(dm)
    e_base = base_dft_energy(mol, dm, xc, restricted)
    geom = mol.atom_coords(unit="Bohr")
    basis = extract_basis(mol)
    centers = [cpp_center] if centers is None else list(centers)
    e_cpp = _cpp_energy_centers(
        geom, dm, basis, params, centers, core_indices, charges)
    return e_base + e_cpp


def fixed_density_total_energy(mol, dm, params, cpp_center=0,
                               core_indices=(0, 1), charges=(2.0, 1.0),
                               centers=None):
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
    centers = [cpp_center] if centers is None else list(centers)
    e_cpp = _cpp_energy_centers(
        geom, dm, basis, params, centers, core_indices, charges)
    return float(e1 + e2 + e_nuc + e_cpp)


def fd_fixed_density(symbol, bond, dm, params, step, builder, centers=None):
    values = {}
    for sign in (1, -1):
        mol = builder(symbol, bond + sign * step)
        values[sign] = fixed_density_total_energy(
            mol, dm, params, centers=centers)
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
