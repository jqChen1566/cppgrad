"""Utilities for the core-density projected CPP."""
import numpy as np


def core_density(mol, mo_coeff, ncore, overlap=None, mo_occ=None, tol=1e-6):
    """Return the density matrix of the explicitly represented core.

    The first ``ncore`` orthonormal molecular orbitals are treated as a
    closed-shell core.  The returned matrix is in the AO basis used by the
    CPP integrals (the same Cartesian basis as ``cppgrad.core.ao_matrices``).

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule with the AO basis.
    mo_coeff : array (nao, nmo)
        Orthonormal orbital coefficients (in the AO basis).
    ncore : int
        Number of spatial core orbitals.
    overlap : array (nao, nao), optional
        Overlap matrix; computed from ``mol`` when omitted.
    mo_occ : array (nmo,), optional
        Occupations.  When supplied, the core orbitals must be doubly
        occupied (occupation 2 within ``tol``).
    """
    C = np.asarray(mo_coeff)
    if C.ndim != 2 or C.shape[1] < ncore:
        raise ValueError("mo_coeff must have at least ncore columns")
    if mo_occ is not None:
        occ = np.asarray(mo_occ)[:ncore]
        if np.any(np.abs(occ - 2.0) > tol):
            raise ValueError("the selected core orbitals are not doubly occupied")
    S = mol.intor("int1e_ovlp") if overlap is None else np.asarray(overlap)
    Cc = C[:, :ncore]
    nelec = 2.0 * np.trace(Cc.T @ S @ Cc)
    if abs(nelec - 2.0 * ncore) > tol:
        raise ValueError(
            "core orbitals are not orthonormal: electron count %.6f" % nelec)
    return 2.0 * (Cc @ Cc.T)
