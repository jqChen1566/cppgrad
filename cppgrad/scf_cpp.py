import inspect

import numpy as np
import pyscf
from pyscf import dft, gto, lib
from pyscf.dft import roks as roks_mod
from pyscf.dft import uks as uks_mod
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


def _base_last_default(cls):
    """Value the base get_veff uses for 'no previous density'.

    PySCF <=2.13 used 0; PySCF >=2.14 uses None.  The installed library is
    inspected instead of hard-coding a version number so the sentinel always
    matches the implementation that super().get_veff resolves to.
    """
    try:
        default = inspect.signature(cls.get_veff).parameters["dm_last"].default
        return 0 if default == 0 else None
    except (TypeError, KeyError, ValueError):
        pass
    # Fallback for environments where the method cannot be introspected.
    try:
        major, minor = (int(part) for part in
                        pyscf.__version__.split(".")[:2])
    except (AttributeError, TypeError, ValueError):
        return None
    return 0 if (major, minor) < (2, 14) else None


_ROHF_LAST_DEFAULT = _base_last_default(rohf_mod.ROHF)
_KS_LAST_DEFAULT = _base_last_default(uks_mod.UKS)


def _normalize_last(value, default):
    """Translate the dm_last/vhf_last sentinel to the installed PySCF convention.

    The old 0 sentinel must become None for PySCF >=2.14 (ROHF.get_veff calls
    dm_last.ndim), and None must become 0 for PySCF <=2.13 (ROHF.get_veff feeds
    it through numpy.asarray without a None check).  Real density arrays pass
    through unchanged.
    """
    if default == 0:
        return 0 if value is None else value
    if value is None:
        return None
    if isinstance(value, (int, float)) and value == 0:
        return None
    return value


def _last_kwargs(dm_last, vhf_last):
    """Forward only a complete pair of real previous arrays.

    Omitting the arguments lets the base class apply its own "no previous
    density" default, so the override does not depend on the sentinel value
    (0 on PySCF <=2.13, None on >=2.14, or any future convention).  A
    ``dm_last`` without a matching ``vhf_last`` is not a usable incremental
    baseline: PySCF's incremental branch would assert, and the full branch
    ignores the pair.  Both are therefore forwarded together or not at all.
    """
    has_dm = dm_last is not None and not (
        np.isscalar(dm_last) and dm_last == 0)
    has_vhf = vhf_last is not None and not (
        np.isscalar(vhf_last) and vhf_last == 0)
    if has_dm and has_vhf:
        return {"dm_last": dm_last, "vhf_last": vhf_last}
    return {}


def _tagged_add(vhf, extra):
    """Add a matrix to an effective potential while preserving PySCF tags.

    DFT energy_elec() reads ecoul/exc from the tagged array instead of
    contracting the Fock matrix, so the tags of the base effective potential
    must survive the CPP addition.
    """
    out = np.asarray(vhf) + extra
    tags = {}
    for name in ("ecoul", "exc", "vj", "vk"):
        if hasattr(vhf, name):
            tags[name] = getattr(vhf, name)
    if tags:
        return lib.tag_array(out, **tags)
    return out


class _NeverMemEnough:
    """Picklable predicate that freezes PySCF's direct JK path."""

    def __call__(self):
        return False


class _CPPMixin:
    """CPP Fock and energy contribution shared by the SCF variants.

    The CPP energy is a functional of the two spin density matrices only, so
    the same contribution is added to every SCF variant.  Subclasses decide
    how the base effective potential and the base energy are evaluated.
    """

    def _init_cpp(self, mol, cpp_params, cpp_center, core_indices, charges,
                  centers=None, core_dm=None):
        if isinstance(cpp_params, (list, tuple)):
            params_list = [dict(p) for p in cpp_params]
        else:
            params_list = [dict(cpp_params)]
        if centers is None:
            self.centers = [int(cpp_center)]
        else:
            self.centers = [int(c) for c in centers]
        if not self.centers:
            raise ValueError("at least one CPP centre is required")
        if len(params_list) == 1 and len(self.centers) > 1:
            params_list = params_list * len(self.centers)
        if len(params_list) != len(self.centers):
            raise ValueError(
                "cpp_params and centers must have the same length")
        self.cpp_params_list = params_list
        self.cpp_params = params_list[0]
        self.cpp_center = self.centers[0]
        self.core_indices = list(core_indices) if core_indices is not None else [0]
        self.charges = (list(charges) if charges is not None
                        else [float(self.cpp_params["core_charge"])])
        self.basis = extract_basis(mol)
        if core_dm is None:
            self.core_dm = None
        else:
            core_dm = np.asarray(core_dm, dtype=float)
            if core_dm.shape != (mol.nao_nr(), mol.nao_nr()):
                raise ValueError("core_dm must be a (nao, nao) matrix")
            self.core_dm = core_dm
        self._fix_eri_path(mol)
        self.atomic_ref_energy = 0.0
        self.atomic_ref_parts = []
        self._cache_key = None
        self._data = None
        self._u = None
        self._u2 = None
        self._fcore = None

    def _fix_eri_path(self, mol):
        """Freeze PySCF's incore/direct ERI choice against process memory.

        PySCF's ``UHF.get_veff``/``RHF.get_jk`` choose between a full incore
        build and an incremental direct build from ``_is_mem_enough()``,
        which reads the current process RSS.  Any earlier allocation that
        raises the RSS (a JAX compilation, for example) therefore changes the
        SCF map.  The choice is made here once, from the basis size and
        ``max_memory``, and frozen for the lifetime of the object.
        """
        nao = int(mol.nao_nr())
        # PySCF's own estimate: 8-fold packed ERIs, nbf**4/1e6 MB.
        eri_mb = nao ** 4 / 1.0e6
        self._eri = None
        if eri_mb < 0.95 * float(self.max_memory):
            try:
                self._eri = mol.intor("int2e", aosym="s8")
            except (MemoryError, RuntimeError):
                self._eri = None
        if self._eri is None:
            # Never let a later RSS drop switch this object to the incore
            # path: the SCF must not depend on process history.
            self._is_mem_enough = _NeverMemEnough()

    def _incremental_baseline(self, dm_last, vhf_last):
        """Strip the previous CPP Fock from the incremental baseline.

        ``vhf_last`` is the full effective potential returned by this
        override, so it already contains ``F_cpp(dm_last)``.  PySCF's
        incremental build adds ``vhf_last`` to the J/K increment of
        ``dm - dm_last``; adding ``F_cpp(dm)`` on top would count the CPP
        twice.  Passing ``vhf_last - F_cpp(dm_last)`` restores the base
        baseline.  PySCF tags (``ecoul``/``exc``/``vj``/``vk``) are kept.
        """
        if dm_last is None or vhf_last is None:
            return vhf_last
        cpp_last = np.asarray(self._cpp_fock(dm_last))
        base = np.asarray(vhf_last)
        if base.ndim == 2 and cpp_last.ndim == 3:
            cpp_last = cpp_last[0] + cpp_last[1]
        base = base - cpp_last
        tags = {}
        for name in ("ecoul", "exc", "vj", "vk"):
            if hasattr(vhf_last, name):
                tags[name] = getattr(vhf_last, name)
        if tags:
            return lib.tag_array(base, **tags)
        return base

    def _set_cpp_data(self, u, u2=None, fcore=None, key=None):
        """Attach precomputed CPP integrals for the current geometry.

        A single ``(u, u2, fcore)`` triple is the backward-compatible form;
        a sequence of triples supplies one entry per CPP centre.
        """
        if u2 is None and fcore is None:
            data = [tuple(np.asarray(x) for x in item) for item in u]
        else:
            data = [(np.asarray(u), np.asarray(u2), np.asarray(fcore))]
        self._data = data
        self._u, self._u2, self._fcore = data[0]
        if key is None:
            geom = self.mol.atom_coords(unit="Bohr")
            key = np.asarray(geom, dtype=np.float64).tobytes()
        self._cache_key = key

    def _cpp_data(self):
        geom = self.mol.atom_coords(unit="Bohr")
        key = np.asarray(geom, dtype=np.float64).tobytes()
        if self._cache_key != key:
            data = []
            for center, p in zip(self.centers, self.cpp_params_list):
                u, u2 = ao_matrices(
                    geom, self.basis, center,
                    p["alpha"], p["lam"], p["n_e"],
                )
                fcore = core_field(
                    geom, center, self.core_indices, self.charges,
                    p.get("delta_c"), p.get("n_c"),
                )
                data.append((np.asarray(u), np.asarray(u2), np.asarray(fcore)))
            self._data = data
            self._u, self._u2, self._fcore = data[0]
            self._cache_key = key
        if self._data is None:
            raise RuntimeError("CPP data not initialised")
        return self._data

    def _as_spin_dm(self, dm):
        arr = np.asarray(dm)
        if arr.ndim == 2:
            arr = np.array([arr * 0.5, arr * 0.5])
        return arr

    def _to_cart_dm(self, dm):
        """Transform spin densities from spherical to Cartesian AOs."""
        if not getattr(self.basis, "spherical", False):
            return dm
        c2s = self.basis.cart2sph
        return np.asarray([c2s @ dm[s] @ c2s.T for s in range(dm.shape[0])])

    def _from_cart_fock(self, fock):
        """Transform spin Fock blocks from Cartesian to spherical AOs."""
        if not getattr(self.basis, "spherical", False):
            return fock
        c2s = self.basis.cart2sph
        return np.asarray([c2s.T @ fock[s] @ c2s for s in range(fock.shape[0])])

    def _cpp_fock(self, dm):
        dm = self._to_cart_dm(self._as_spin_dm(dm))
        if self.core_dm is not None:
            dm = np.asarray(dm) - 0.5 * self.core_dm
        ptot = dm[0] + dm[1]
        out = np.zeros_like(dm)
        for (u, u2, fcore), p in zip(self._cpp_data(),
                                     self.cpp_params_list):
            alpha = p["alpha"]
            tr_u = np.einsum("mn,xnm->x", ptot, u)
            field = fcore - tr_u
            for s in range(2):
                mat = np.einsum("x,xmn->mn", field, u) - 0.5 * u2
                for x in range(3):
                    mat = mat + u[x] @ dm[s] @ u[x]
                out[s] += alpha * mat
        return self._from_cart_fock(out)

    def _cpp_energy(self, dm):
        dm = self._to_cart_dm(self._as_spin_dm(dm))
        if self.core_dm is not None:
            dm = np.asarray(dm) - 0.5 * self.core_dm
        ptot = dm[0] + dm[1]
        energy = 0.0
        for (u, u2, fcore), p in zip(self._cpp_data(),
                                     self.cpp_params_list):
            alpha = p["alpha"]
            tr_u = np.einsum("mn,xnm->x", ptot, u)
            field = fcore - tr_u
            tr_u2 = np.einsum("mn,nm->", ptot, u2)
            ex = 0.0
            for s in range(2):
                for x in range(3):
                    ex += np.trace(dm[s] @ u[x] @ dm[s] @ u[x])
            energy += -0.5 * alpha * (
                np.dot(field, field) + tr_u2 - ex)
        return energy

    def _cpp_fock_response(self, dm1):
        """Linear response of the CPP Fock to a spin-density perturbation.

        The CPP Fock is linear in the density, so the response is the
        density-dependent part of ``_cpp_fock(dm1)``:
        alpha * [-Tr(dm1 u) u + sum_x u_x dm1_s u_x] per spin block; the
        density-independent fcore*u - u^2/2 terms are omitted.
        """
        dm1 = self._to_cart_dm(self._as_spin_dm(dm1))
        ptot = dm1[0] + dm1[1]
        out = np.zeros_like(dm1)
        for (u, u2, fcore), p in zip(self._cpp_data(),
                                     self.cpp_params_list):
            alpha = p["alpha"]
            tr_u = np.einsum("mn,xnm->x", ptot, u)
            for s in range(2):
                mat = -np.einsum("x,xmn->mn", tr_u, u)
                for x in range(3):
                    mat = mat + u[x] @ dm1[s] @ u[x]
                out[s] += alpha * mat
        return self._from_cart_fock(out)

    def cpp_energy(self, dm):
        """CPP energy for a fixed density (no self-consistency)."""
        return self._cpp_energy(dm)

    def cpp_fock(self, dm):
        """CPP Fock contribution for a fixed density (no self-consistency)."""
        return self._cpp_fock(dm)


class CPP_ROHF(_CPPMixin, rohf_mod.ROHF):
    def __init__(self, mol, cpp_params, cpp_center=0, core_indices=None,
                 charges=None, centers=None, core_dm=None):
        super().__init__(mol)
        self._init_cpp(mol, cpp_params, cpp_center, core_indices, charges,
                       centers=centers, core_dm=core_dm)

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

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        # Forward only real previous arrays; the base class applies its own
        # "no previous density" default (0 on PySCF <=2.13, None on >=2.14).
        # The baseline is stripped of the previous CPP Fock so the incremental
        # base build and the full base build give the same total potential.
        kwargs = _last_kwargs(dm_last, vhf_last)
        if "vhf_last" in kwargs:
            kwargs["vhf_last"] = self._incremental_baseline(
                kwargs.get("dm_last"), kwargs["vhf_last"])
        vhf = super().get_veff(mol, dm, hermi=hermi, **kwargs)
        if dm is None:
            dm = self.make_rdm1()
        return np.asarray(vhf) + self._cpp_fock(dm)

    def gen_response(self, mo_coeff=None, mo_occ=None, hermi=0,
                     max_memory=None, with_nlc=True):
        """UHF/ROHF response plus the CPP density response.

        PySCF's second-order ROHF solver builds the orbital Hessian from
        this response; the CPP term supplies the density derivative of the
        CPP Fock that the base ROHF Hessian lacks.
        """
        base = super().gen_response(mo_coeff, mo_occ, hermi=hermi,
                                    max_memory=max_memory, with_nlc=with_nlc)

        def vind(dm1):
            return np.asarray(base(dm1)) + self._cpp_fock_response(dm1)

        return vind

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
        e_cpp = e_cpp - self.atomic_ref_energy
        self.scf_summary["cpp"] = e_cpp
        return e_hf - e_spur + e_cpp, None


class _CPPKS(_CPPMixin):
    """Common DFT glue for U/RO Kohn-Sham.

    PySCF's DFT energy_elec() uses the tagged ecoul/exc values, not the Fock
    matrix, so no spurious 1/2 Tr[P F_cpp] term appears.  The CPP energy is
    added to the base electronic energy directly.
    """

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        # See CPP_ROHF.get_veff: omit the sentinel so the base class uses its
        # own "no previous density" default, and strip the previous CPP Fock
        # from the incremental baseline.
        kwargs = _last_kwargs(dm_last, vhf_last)
        if "vhf_last" in kwargs:
            kwargs["vhf_last"] = self._incremental_baseline(
                kwargs.get("dm_last"), kwargs["vhf_last"])
        vhf = super().get_veff(mol, dm, hermi=hermi, **kwargs)
        if dm is None:
            dm = self.make_rdm1()
        return _tagged_add(vhf, self._cpp_fock(dm))

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None:
            dm = self.make_rdm1()
        dm_arr = self._as_spin_dm(dm)
        e_base, e2 = super().energy_elec(dm, h1e, vhf)
        e_cpp = self._cpp_energy(dm_arr) - self.atomic_ref_energy
        self.scf_summary["cpp"] = e_cpp
        return e_base + e_cpp, e2


class CPP_UKS(_CPPKS, uks_mod.UKS):
    """Unrestricted Kohn-Sham with an additional CPP Fock contribution."""

    def __init__(self, mol, cpp_params, cpp_center=0, core_indices=None, charges=None,
                 xc="PBE", centers=None, core_dm=None):
        uks_mod.UKS.__init__(self, mol, xc=xc)
        self._init_cpp(mol, cpp_params, cpp_center, core_indices, charges,
                       centers=centers, core_dm=core_dm)


class CPP_ROKS(_CPPKS, roks_mod.ROKS):
    """Restricted open-shell Kohn-Sham with a CPP Fock contribution."""

    def __init__(self, mol, cpp_params, cpp_center=0, core_indices=None, charges=None,
                 xc="PBE", centers=None, core_dm=None):
        roks_mod.ROKS.__init__(self, mol, xc=xc)
        self._init_cpp(mol, cpp_params, cpp_center, core_indices, charges,
                       centers=centers, core_dm=core_dm)


def _alpha0_density(mf, mol, cpp_params, cpp_center, core_indices, charges,
                    conv_tol, max_cycle, verbose, centers=None, core_dm=None):
    mf._cpp_data()
    if isinstance(cpp_params, (list, tuple)):
        guess_params = [dict(p) for p in cpp_params]
        for p in guess_params:
            p["alpha"] = 0.0
    else:
        guess_params = dict(cpp_params)
        guess_params["alpha"] = 0.0
    # Do not allocate a second ERI array for the short-lived seed object.
    saved_max_memory = getattr(mol, "max_memory", None)
    if saved_max_memory is not None:
        mol.max_memory = 1.0e-6
    try:
        guess = CPP_ROHF(mol, guess_params, cpp_center, core_indices, charges,
                         centers=centers, core_dm=core_dm)
    finally:
        if saved_max_memory is not None:
            mol.max_memory = saved_max_memory
    guess._data = mf._data
    guess._u, guess._u2, guess._fcore = mf._data[0]
    guess._cache_key = mf._cache_key
    # Reuse the frozen ERI path so the seed and the main SCF use the same
    # base Fock construction regardless of process memory.
    guess._eri = mf._eri
    guess.max_memory = mf.max_memory
    if "_is_mem_enough" in mf.__dict__:
        guess._is_mem_enough = mf._is_mem_enough
    guess.conv_tol = conv_tol
    guess.max_cycle = max_cycle
    guess.verbose = verbose
    guess.kernel()
    return guess.make_rdm1()


def run_cpp_rohf(mol, cpp_params, cpp_center=0, core_indices=None, charges=None,
                 conv_tol=1.0e-10, max_cycle=200, dm0=None, verbose=0, cpp_data=None,
                 atomic_reference=False, centers=None, newton_fallback=True,
                 core_dm=None):
    mf = CPP_ROHF(mol, cpp_params, cpp_center, core_indices, charges,
                  centers=centers, core_dm=core_dm)
    if atomic_reference:
        if isinstance(cpp_params, (list, tuple)):
            raise ValueError(
                "atomic_reference supports one parameter set, not a list")
        from cppgrad.atomic_ref import atomic_reference_energy
        e_ref, parts = atomic_reference_energy(mol, cpp_params, [cpp_center])
        mf.atomic_ref_energy = e_ref
        mf.atomic_ref_parts = parts
    if cpp_data is not None:
        mf._set_cpp_data(*cpp_data)
    if dm0 is None:
        dm0 = _alpha0_density(
            mf, mol, cpp_params, cpp_center, core_indices, charges,
            conv_tol, max_cycle, verbose, centers=centers, core_dm=core_dm,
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
    if not newton_fallback:
        raise RuntimeError(
            "CPP-ROHF did not converge with level shifts; "
            "Newton fallback disabled (newton_fallback=True enables it)")
    newton = mf.newton()
    newton.conv_tol = conv_tol
    newton.max_cycle = 100
    newton.verbose = verbose
    newton.kernel(dm0=dm0)
    if newton.converged:
        return newton
    dm_guess = _alpha0_density(
        mf, mol, cpp_params, cpp_center, core_indices, charges,
        conv_tol, max_cycle, verbose, centers=centers, core_dm=core_dm,
    )
    for shift in [0.2, 0.5, 1.0]:
        mf.diis = False
        mf.level_shift = shift
        mf.kernel(dm0=dm_guess)
        if mf.converged:
            return mf
    if not newton_fallback:
        raise RuntimeError(
            "CPP-ROHF did not converge with level shifts and alpha=0 seed; "
            "Newton fallback disabled (newton_fallback=True enables it)")
    newton = mf.newton()
    newton.conv_tol = conv_tol
    newton.max_cycle = 100
    newton.verbose = verbose
    newton.kernel(dm0=dm_guess)
    if not newton.converged:
        raise RuntimeError("CPP-ROHF did not converge")
    return newton


def _plain_dft_density(mol, xc, restricted, conv_tol, max_cycle, verbose, dm0=None):
    """Converge the CPP-free functional to seed the CPP SCF.

    ROKS with a nonlocal-correlation functional can fail from the default
    guess on heavy alkaline-earth hydrides (BaH with wB97M-V).  The fallback
    ladder is: level shifts, Newton, then a converged UKS density, which is a
    valid two-spin-block guess for ROKS.
    """
    # The seed only needs to place the CPP SCF in the right basin; a tight
    # 1e-10 plain-DFT convergence is not required and can stall for ROKS.
    seed_tol = max(conv_tol, 1.0e-8)
    base = dft.ROKS(mol, xc=xc) if restricted else dft.UKS(mol, xc=xc)
    base.conv_tol = seed_tol
    base.max_cycle = max_cycle
    base.verbose = verbose
    base.kernel(dm0=dm0)
    if base.converged:
        return base.make_rdm1()

    for shift in (0.2, 0.5, 1.0, 2.0):
        base.level_shift = shift
        base.kernel(dm0=dm0)
        if base.converged:
            return base.make_rdm1()

    try:
        newton = base.newton()
        newton.conv_tol = conv_tol
        newton.max_cycle = 100
        newton.verbose = verbose
        newton.kernel(dm0=dm0)
        if newton.converged:
            return newton.make_rdm1()
    except Exception:
        pass

    if restricted:
        uks = dft.UKS(mol, xc=xc)
        uks.conv_tol = seed_tol
        uks.max_cycle = max_cycle
        uks.verbose = verbose
        uks.kernel(dm0=dm0)
        if uks.converged:
            dm_uks = uks.make_rdm1()
            base.level_shift = 0.0
            base.kernel(dm0=dm_uks)
            if base.converged:
                return base.make_rdm1()
            for shift in (0.2, 0.5, 1.0, 2.0):
                base.level_shift = shift
                base.kernel(dm0=dm_uks)
                if base.converged:
                    return base.make_rdm1()
            # A converged UKS density is already a valid seed for the CPP
            # ROKS SCF; do not require the plain ROKS seed to converge.
            return dm_uks

    raise RuntimeError(f"CPP-free {type(base).__name__} did not converge")


def _run_cpp_dft(mol, cpp_params, xc, restricted, cpp_center, core_indices, charges,
                 conv_tol, max_cycle, dm0, verbose, cpp_data, centers=None,
                 core_dm=None):
    cls = CPP_ROKS if restricted else CPP_UKS
    mf = cls(mol, cpp_params, cpp_center, core_indices, charges, xc=xc,
             centers=centers, core_dm=core_dm)
    if cpp_data is not None:
        mf._set_cpp_data(*cpp_data)
    if dm0 is None:
        dm0 = _plain_dft_density(mol, xc, restricted, conv_tol, max_cycle, verbose)
    mf.conv_tol = conv_tol
    mf.max_cycle = max_cycle
    mf.verbose = verbose
    mf.kernel(dm0=dm0)
    if mf.converged:
        return mf
    for shift in [0.2, 0.5, 1.0, 2.0]:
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
    raise RuntimeError(f"CPP-{cls.__name__} ({xc}) did not converge")


def run_cpp_uks(mol, cpp_params, xc="PBE", cpp_center=0, core_indices=None, charges=None,
                conv_tol=1.0e-10, max_cycle=200, dm0=None, verbose=0, cpp_data=None,
                centers=None, core_dm=None):
    return _run_cpp_dft(
        mol, cpp_params, xc, False, cpp_center, core_indices, charges,
        conv_tol, max_cycle, dm0, verbose, cpp_data, centers=centers,
        core_dm=core_dm,
    )


def run_cpp_roks(mol, cpp_params, xc="PBE", cpp_center=0, core_indices=None, charges=None,
                 conv_tol=1.0e-10, max_cycle=200, dm0=None, verbose=0, cpp_data=None,
                 centers=None, core_dm=None):
    return _run_cpp_dft(
        mol, cpp_params, xc, True, cpp_center, core_indices, charges,
        conv_tol, max_cycle, dm0, verbose, cpp_data, centers=centers,
        core_dm=core_dm,
    )
