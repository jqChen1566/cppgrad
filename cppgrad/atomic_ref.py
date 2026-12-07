"""Atomic-reference CPP energies for single-centre collapse diagnostics.

The molecular CPP energy contains the negative fluctuation term
``-1/2 alpha Tr[P U P U]``.  For an isolated atom the core field vanishes,
so this term gives a finite, density-dependent offset.  The physical
polarisation energy of a molecule is estimated as

    E_CPP^phys = E_CPP(mol) - sum_atoms E_CPP(atom, spherical)

with the atomic term evaluated from the isolated atom in the same basis and
ECP.  This module only supplies the energy-level reference; the SCF Fock
matrix is not modified.
"""

import numpy as np
from pyscf import gto, scf

from cppgrad.core import cpp_energy, extract_basis


def atomic_cpp_energy(symbol, basis, ecp, params, spin=0, unit="Bohr",
                      cart=True, conv_tol=1.0e-10, max_cycle=300):
    """CPP energy of an isolated atom with its spherical SCF density."""
    mol = gto.M(
        atom=f"{symbol} 0 0 0",
        basis={symbol: basis},
        ecp={symbol: ecp},
        spin=spin,
        charge=0,
        unit=unit,
        cart=cart,
        verbose=0,
    )
    mol.build()
    mf = scf.RHF(mol) if spin == 0 else scf.ROHF(mol)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = 0
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"atomic SCF for {symbol} did not converge")
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 2:
        dm = np.array([dm * 0.5, dm * 0.5])
    basis_obj = extract_basis(mol)
    energy = cpp_energy(
        mol.atom_coords(unit="Bohr"), dm[0], dm[1], basis_obj, 0,
        params["alpha"], params["lam"], params["n_e"],
        [0], [params["core_charge"]],
        params.get("delta_c"), params.get("n_c"),
    )
    return float(energy), mol, mf


def atomic_reference_energy(mol, params, centers, spin=0, **kwargs):
    """Sum of isolated-atom CPP energies for the given molecular centres."""
    total = 0.0
    parts = []
    for center in centers:
        symbol = mol.atom_symbol(center)
        basis = mol._basis[symbol]
        ecp = mol._ecp[symbol]
        energy, _, _ = atomic_cpp_energy(
            symbol, basis, ecp, params, spin=spin, **kwargs)
        parts.append(float(energy))
        total += float(energy)
    return total, parts
