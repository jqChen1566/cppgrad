import numpy as np
from pyscf import gto
from pyscf.scf import rohf as rohf_mod

from cppgrad.core import ao_matrices, core_field, extract_basis


def build_from_geometry(symbol, geometry, basis_metal="stuttgart_dz", basis_h="sto-3g"):
    geometry = np.asarray(geometry, dtype=np.float64)
    atom = (
        f"{symbol} {geometry[0,0]:.16f} {geometry[0,1]:.16f} {geometry[0,2]:.16f}; "
        f"H {geometry[1,0]:.16f} {geometry[1,1]:.16f} {geometry[1,2]:.16f}"
    )
    mol = gto.M(
        atom=atom,
        basis={symbol: basis_metal, "H": basis_h},
        ecp={symbol: basis_metal},
        unit="Bohr",
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


def build_diatomic_custom(symbol, bond, basis_metal, basis_h="cc-pvdz"):
    atom = f"{symbol} 0 0 0; H 0 0 {bond:.16f}"
    mol = gto.M(
        atom=atom,
        basis={symbol: basis_metal, "H": basis_h},
        ecp={symbol: "stuttgart_dz"},
        unit="Bohr",
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


def build_diatomic(symbol, bond, basis_metal="stuttgart_dz", basis_h="sto-3g"):
    atom = f"{symbol} 0 0 0; H 0 0 {bond:.16f}"
    mol = gto.M(
        atom=atom,
        basis={symbol: basis_metal, "H": basis_h},
        ecp={symbol: basis_metal},
        unit="Bohr",
        spin=1,
        charge=0,
        cart=True,
        verbose=0,
    )
    mol.build()
    return mol


class CPP_ROHF(rohf_mod.ROHF):
    def __init__(self, mol, cpp_params, cpp_center=0, core_indices=None, charges=None):
        super().__init__(mol)
        self.cpp_params = dict(cpp_params)
        self.cpp_center = cpp_center
        self.core_indices = list(core_indices) if core_indices is not None else [0]
        self.charges = list(charges) if charges is not None else [float(cpp_params["core_charge"])]
        self.basis = extract_basis(mol)
        self._cache_key = None
        self._u = None
        self._u2 = None
        self._fcore = None

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
                 diis_start_cycle=None, level_shift_factor=None, damp_factor=None,
                 fock_last=None):
        f = super().get_fock(
            h1e, s1e, vhf, dm, cycle, diis, diis_start_cycle, level_shift_factor,
            0.0, fock_last,
        )
        factor = self.damp if damp_factor is None else damp_factor
        start = self.diis_start_cycle if diis_start_cycle is None else diis_start_cycle
        if 0 <= cycle < start - 1 and abs(factor) > 1.0e-4 and fock_last is not None:
            f = f - (f - fock_last) * factor
        return f

    def _cpp_data(self):
        geom = self.mol.atom_coords(unit="Bohr")
        key = np.asarray(geom, dtype=np.float64).tobytes()
        if self._cache_key != key:
            u, u2 = ao_matrices(
                geom, self.basis, self.cpp_center,
                self.cpp_params["alpha"], self.cpp_params["lam"], self.cpp_params["n_e"],
            )
            fcore = core_field(
                geom, self.cpp_center, self.core_indices, self.charges,
                self.cpp_params.get("delta_c"), self.cpp_params.get("n_c"),
            )
            self._u = np.asarray(u)
            self._u2 = np.asarray(u2)
            self._fcore = np.asarray(fcore)
            self._cache_key = key
        return self._u, self._u2, self._fcore

    def _as_spin_dm(self, dm):
        arr = np.asarray(dm)
        if arr.ndim == 2:
            arr = np.array([arr * 0.5, arr * 0.5])
        return arr

    def _cpp_fock(self, dm):
        u, u2, fcore = self._cpp_data()
        dm = self._as_spin_dm(dm)
        ptot = dm[0] + dm[1]
        tr_u = np.einsum("mn,xnm->x", ptot, u)
        field = fcore - tr_u
        alpha = self.cpp_params["alpha"]
        out = np.zeros_like(dm)
        for s in range(2):
            mat = np.einsum("x,xmn->mn", field, u) - 0.5 * u2
            for x in range(3):
                mat = mat + u[x] @ dm[s] @ u[x]
            out[s] = alpha * mat
        return out

    def _cpp_energy(self, dm):
        u, u2, fcore = self._cpp_data()
        dm = self._as_spin_dm(dm)
        ptot = dm[0] + dm[1]
        tr_u = np.einsum("mn,xnm->x", ptot, u)
        field = fcore - tr_u
        tr_u2 = np.einsum("mn,nm->", ptot, u2)
        ex = 0.0
        for s in range(2):
            for x in range(3):
                ex += np.trace(dm[s] @ u[x] @ dm[s] @ u[x])
        return -0.5 * self.cpp_params["alpha"] * (np.dot(field, field) + tr_u2 - ex)

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        vhf = super().get_veff(mol, dm, dm_last, vhf_last, hermi)
        if dm is None:
            dm = self.make_rdm1()
        return np.asarray(vhf) + self._cpp_fock(dm)

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None:
            dm = self.make_rdm1()
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        e_hf, _ = super().energy_elec(dm, h1e, vhf)
        dm_arr = self._as_spin_dm(dm)
        fcpp = self._cpp_fock(dm_arr)
        e_spur = 0.5 * sum(np.einsum("ij,ji->", dm_arr[s], fcpp[s]) for s in range(2))
        e_cpp = self._cpp_energy(dm_arr)
        return e_hf - e_spur + e_cpp, None


def _alpha0_density(mf, mol, cpp_params, cpp_center, core_indices, charges,
                    conv_tol, max_cycle, verbose):
    mf._cpp_data()
    guess_params = dict(cpp_params)
    guess_params["alpha"] = 0.0
    guess = CPP_ROHF(mol, guess_params, cpp_center, core_indices, charges)
    guess._u = mf._u
    guess._u2 = mf._u2
    guess._fcore = mf._fcore
    guess._cache_key = mf._cache_key
    guess.conv_tol = conv_tol
    guess.max_cycle = max_cycle
    guess.verbose = verbose
    guess.kernel()
    return guess.make_rdm1()


def run_cpp_rohf(mol, cpp_params, cpp_center=0, core_indices=None, charges=None,
                 conv_tol=1.0e-10, max_cycle=200, dm0=None, verbose=0):
    mf = CPP_ROHF(mol, cpp_params, cpp_center, core_indices, charges)
    if dm0 is None:
        dm0 = _alpha0_density(
            mf, mol, cpp_params, cpp_center, core_indices, charges,
            conv_tol, max_cycle, verbose,
        )
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = verbose
    for shift in [0.2, 0.5, 1.0, 2.0]:
        mf.diis = False
        mf.level_shift = shift
        mf.kernel(dm0=dm0)
        if mf.converged:
            return mf
    newton = mf.newton()
    newton.conv_tol = conv_tol
    newton.max_cycle = 100
    newton.verbose = verbose
    newton.kernel(dm0=dm0)
    if newton.converged:
        return newton
    dm_guess = _alpha0_density(
        mf, mol, cpp_params, cpp_center, core_indices, charges,
        conv_tol, max_cycle, verbose,
    )
    for shift in [0.2, 0.5, 1.0]:
        mf.diis = False
        mf.level_shift = shift
        mf.kernel(dm0=dm_guess)
        if mf.converged:
            return mf
    newton = mf.newton()
    newton.conv_tol = conv_tol
    newton.max_cycle = 100
    newton.verbose = verbose
    newton.kernel(dm0=dm_guess)
    if not newton.converged:
        raise RuntimeError("CPP-ROHF did not converge")
    return newton
