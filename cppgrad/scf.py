import numpy as np
from pyscf import gto, scf


def build_mol(geometry, basis_ca="stuttgart_dz", basis_h="sto-3g", unit="Bohr"):
    geometry = np.asarray(geometry, dtype=np.float64)
    atom = [[i, tuple(row)] for i, row in enumerate(geometry)]
    symbols = ["Ca", "H"]
    atom_str = "; ".join(
        f"{symbols[i]} {row[0]:.16f} {row[1]:.16f} {row[2]:.16f}"
        for i, row in atom
    )
    mol = gto.M(
        atom=atom_str,
        basis={"Ca": basis_ca, "H": basis_h},
        ecp={"Ca": basis_ca},
        unit=unit,
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


def run_rohf(geometry, conv_tol=1.0e-12, max_cycle=200):
    mol = build_mol(geometry)
    mf = scf.ROHF(mol)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("ROHF did not converge")
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 3 and dm.shape[0] == 2:
        dm_alpha, dm_beta = dm[0], dm[1]
    elif isinstance(dm, (tuple, list)):
        dm_alpha, dm_beta = dm
    else:
        dm_alpha = dm * 0.5
        dm_beta = dm * 0.5
    return mol, mf, np.asarray(dm_alpha), np.asarray(dm_beta)
