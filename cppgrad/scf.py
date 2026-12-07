import numpy as np
from pyscf import gto, scf

# Fuentealba (7s5p2d) exponents scaled by the ratio of the valence s
# <r^2> values used in the original paper (M7).  The 6s4p2d basis omits the
# two most diffuse s and one most diffuse p function of the 7s5p set.
SCALE = {"Ca": 1.0, "Sr": 0.853, "Ba": 0.693}
MEDIUM_S = [3.0, 1.0, 0.3, 0.1, 0.05, 0.025]
MEDIUM_P = [1.0, 0.3, 0.1, 0.03]


def medium_basis(symbol):
    """6s4p2d metal basis used for the production R_e / omega_e scans."""
    scale = SCALE[symbol]
    basis = [[0, [e * scale, 1.0]] for e in MEDIUM_S]
    basis += [[1, [e * scale, 1.0]] for e in MEDIUM_P]
    basis += [[2, [1.0 * scale, 1.0]], [2, [0.15 * scale, 1.0]]]
    return basis


def build_diatomic_medium(symbol, bond, basis_h="cc-pvdz", ecp="stuttgart_dz"):
    """Diatomic hydride on the 6s4p2d metal basis with the stuttgart ECP."""
    atom = f"{symbol} 0 0 0; H 0 0 {bond:.16f}"
    mol = gto.M(
        atom=atom,
        basis={symbol: medium_basis(symbol), "H": basis_h},
        ecp={symbol: ecp},
        unit="Bohr",
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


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
