"""Frozen-core CPP-ROHF: fixed core orbitals, valence optimized in their complement."""
import numpy as np
from pyscf import lib
from pyscf.scf.rohf import get_roothaan_fock

from cppgrad.scf_cpp import CPP_ROHF


def valence_basis(mol, core_coeff):
    """S-orthonormal basis of the complement of the core orbitals."""
    Cc = np.asarray(core_coeff, dtype=float)
    S = mol.intor("int1e_ovlp")
    nc = Cc.shape[1]
    nao = S.shape[0]
    X = []
    for j in range(nao):
        v = np.zeros(nao)
        v[j] = 1.0
        v -= Cc @ (Cc.T @ S @ v)
        for u in X:
            v -= u * (u.T @ S @ v)
        n = np.sqrt(v.T @ S @ v)
        if n > 1e-7:
            X.append(v / n)
        if len(X) == nao - nc:
            break
    Xv = np.array(X).T
    U = np.hstack([Cc, Xv])
    return U, Xv


class FrozenCoreCPP_ROHF(CPP_ROHF):
    """CPP-ROHF with the lowest ``ncore`` orbitals held fixed.

    The Fock matrices are block-diagonalized in the basis ``U = [Cc, Xv]``:
    the core-valence blocks are removed and the core block is set to the
    reference orbital energies.  The SCF therefore optimizes only the valence
    orbitals, while the density still contains the frozen core.  The open-shell
    valence orbital is tracked by maximum overlap with ``open_ref`` so that the
    sigma/pi ordering does not swap between cycles.
    """

    def __init__(self, mol, cpp_params, core_coeff, mo_coeff_ref, mo_occ_ref,
                 cpp_center=0, core_indices=None, charges=None, centers=None,
                 core_dm=None, core_energies=None):
        super().__init__(mol, cpp_params, cpp_center, core_indices, charges,
                         centers=centers, core_dm=core_dm)
        self.core_coeff = np.asarray(core_coeff, dtype=float)
        self.ncore = self.core_coeff.shape[1]
        self.S = mol.intor("int1e_ovlp")
        self.U, self.Xv = valence_basis(mol, self.core_coeff)
        self.cv_ref = np.asarray(mo_coeff_ref, dtype=float)[:, self.ncore:]
        self.occ_ref_val = np.asarray(mo_occ_ref, dtype=float)[self.ncore:]
        if core_energies is None:
            core_energies = np.zeros(self.ncore)
        self.core_energies = np.asarray(core_energies, dtype=float)
        self._occ = None
        # valence electrons and the closed/open split
        self.nval = int(mol.nelectron) - 2 * self.ncore
        self.nclose_val = self.nval // 2
        self.nopen_val = self.nval - 2 * self.nclose_val

    def _project(self, mat):
        U = self.U
        nc = self.ncore
        m = U.T @ mat @ U
        m[:nc, :] = 0.0
        m[:, :nc] = 0.0
        m[np.arange(nc), np.arange(nc)] = self.core_energies
        return self.S @ U @ m @ U.T @ self.S

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1,
                 diis=None, **kwargs):
        if h1e is None:
            h1e = self.get_hcore()
        if s1e is None:
            s1e = self.get_ovlp()
        if dm is None:
            dm = self.make_rdm1()
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        dm = np.asarray(dm)
        if dm.ndim == 2:
            dm = np.array([dm * 0.5, dm * 0.5])
        focka = self._project(h1e + vhf[0])
        fockb = self._project(h1e + vhf[1])
        f = get_roothaan_fock((focka, fockb), dm, s1e)
        return lib.tag_array(f, focka=focka, fockb=fockb)

    def eig(self, fock, s, overwrite=False, x=None):
        nc = self.ncore
        U = self.U
        S = np.asarray(s)
        Fv = U[:, nc:].T @ np.asarray(fock) @ U[:, nc:]
        ev, uv = np.linalg.eigh(Fv)
        Cv = U[:, nc:] @ uv
        nv = Cv.shape[1]

        focka = getattr(fock, "focka", None)
        fockb = getattr(fock, "fockb", None)
        if focka is not None:
            ea_v = np.einsum("pi,pi->i", Cv, np.asarray(focka) @ Cv).real
            eb_v = np.einsum("pi,pi->i", Cv, np.asarray(fockb) @ Cv).real
        else:
            ea_v = eb_v = ev.copy()

        # track every valence orbital by maximum overlap with the reference
        from scipy.optimize import linear_sum_assignment
        ov = np.abs(Cv.T @ S @ self.cv_ref)
        _, col = linear_sum_assignment(-ov)
        order = np.argsort(col)
        Cv = Cv[:, order]
        ev = ev[order]
        ea_v = ea_v[order]
        eb_v = eb_v[order]
        occ_v = self.occ_ref_val.copy()
        self._occ = np.concatenate([np.full(nc, 2.0), occ_v])

        c = np.hstack([self.core_coeff, Cv])
        e = np.concatenate([np.full(nc, -1.0e3), ev])
        ea = np.concatenate([np.full(nc, -1.0e3), ea_v])
        eb = np.concatenate([np.full(nc, -1.0e3), eb_v])
        e = lib.tag_array(e, mo_ea=ea, mo_eb=eb)
        return e, c

    def get_occ(self, mo_energy=None, mo_coeff=None):
        if self._occ is not None:
            return self._occ.copy()
        return super().get_occ(mo_energy, mo_coeff)

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        """Off-diagonal block of the projected effective Fock in the MO basis."""
        if fock is None:
            dm1 = self.make_rdm1(mo_coeff, mo_occ)
            fock = self.get_fock(dm=dm1)
        fmo = np.asarray(mo_coeff).T @ np.asarray(fock) @ np.asarray(mo_coeff)
        occ = np.asarray(mo_occ) > 0
        vir = ~occ
        return fmo[vir][:, occ].ravel()
