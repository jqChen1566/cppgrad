"""Exact ROHF orbital Hessian from a JAX energy functional.

PySCF 2.14 has no ROHF analytic Hessian (``scf.rohf.ROHF.Hessian`` is an
invalid method), and the soscf ROHF orbital Hessian has systematic errors
for a few open-shell rotations.  This module builds the ROHF+CPP energy as
a function of the spatial orbital rotation parameters,

    C(X) = C0 expm(X),   P_a = C[:, occ_a] C[:, occ_a]^T,
                         P_b = C[:, occ_b] C[:, occ_b]^T,

with ``occ_a = occ > 0`` (core + open) and ``occ_b = occ == 2`` (core), the
AO integrals held fixed, and the CPP energy added for every CPP centre.
The gradient and Hessian with respect to the packed rotations are then
obtained by automatic differentiation.  At the converged SCF point the
gradient vanishes and the Hessian is the exact ROHF orbital Hessian,
including the CPP density response (through the CPP energy functional).

The nuclear Hessian uses the S-metric parameterization
``C(X;R) = S(R)^(-1/2) S0^(1/2) C0 exp(X)`` and the analytic orbital Hessian,
``H = S - M^T H_XX^-1 M``, with S and M from central differences of the
functional.  The bond-stretch curvature is validated against production
finite-difference frequencies; the non-stretch blocks of the full 6 x 6
Hessian remain limited by skeleton finite-difference noise.
"""
import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

from cppgrad.core import cpp_energy


def rotation_pairs(occ):
    """Unique ROHF rotations: occupied->virtual and core->open."""
    occ_a = np.where(occ > 0)[0]
    occ_b = np.where(occ == 2)[0]
    vir = np.where(occ == 0)[0]
    core = np.where(occ == 2)[0]
    open_ = np.where(occ == 1)[0]
    pairs = [(int(i), int(a)) for i in occ_a for a in vir]
    pairs += [(int(i), int(a)) for i in core for a in open_]
    return occ_a, occ_b, pairs


def _cpp_energy_all(mf, geom, pa, pb):
    total = 0.0
    for center, p in zip(mf.centers, mf.cpp_params_list):
        total = total + cpp_energy(
            geom, pa, pb, mf.basis, center,
            p["alpha"], p["lam"], p["n_e"],
            list(mf.core_indices), list(mf.charges),
            p.get("delta_c"), p.get("n_c"),
        )
    return total


def energy_functional(mf, mo=None, occ=None, s_metric=False, s0=None):
    """Return (energy(x), pairs) for the ROHF+CPP energy functional.

    With ``s_metric=True`` the orbitals are parameterized as
    ``C(X;R) = S(R)^(-1/2) S0^(1/2) C0 expm(X)``, which satisfies
    ``C^T S(R) C = I`` at every geometry and reduces to ``C0`` at R0.
    The geometric derivatives then include the overlap/Pulay terms.
    """
    mo = np.asarray(mf.mo_coeff if mo is None else mo)
    occ = np.asarray(mf.mo_occ if occ is None else occ)
    nmo = mo.shape[1]
    occ_a, occ_b, pairs = rotation_pairs(occ)
    h = np.asarray(mf.get_hcore())
    eri = mf.mol.intor("int2e", aosym="s1").reshape(nmo, nmo, nmo, nmo)
    enuc = float(mf.energy_nuc())
    geom = np.asarray(mf.mol.atom_coords(unit="Bohr"))
    occ_a_j = jnp.asarray(occ_a)
    occ_b_j = jnp.asarray(occ_b)
    c0 = jnp.asarray(mo)
    h_j = jnp.asarray(h)
    eri_j = jnp.asarray(eri)
    s0_half = None
    if s_metric:
        s0 = mf.mol.intor("int1e_ovlp") if s0 is None else np.asarray(s0)
        w0, v0 = np.linalg.eigh(s0)
        s0_half = jnp.asarray(v0 @ np.diag(np.sqrt(w0)) @ v0.T)
        s_cur = jnp.asarray(mf.mol.intor("int1e_ovlp"))
        w, v = jnp.linalg.eigh(s_cur)
        s_inv_sqrt = v @ jnp.diag(1.0 / jnp.sqrt(w)) @ v.T

    def unpack(x):
        xm = jnp.zeros((nmo, nmo))
        for k, (i, a) in enumerate(pairs):
            xm = xm.at[a, i].set(x[k])
            xm = xm.at[i, a].set(-x[k])
        return xm

    def energy(x):
        c = c0 @ expm(unpack(x))
        if s_metric:
            c = s_inv_sqrt @ s0_half @ c
        ca = c[:, occ_a_j]
        cb = c[:, occ_b_j]
        pa = ca @ ca.T
        pb = cb @ cb.T
        pt = pa + pb
        e = jnp.einsum("pq,pq->", h_j, pt)
        vj = jnp.einsum("pqrs,rs->pq", eri_j, pt)
        e = e + 0.5 * jnp.einsum("pq,pq->", pt, vj)
        vka = jnp.einsum("prqs,rs->pq", eri_j, pa)
        vkb = jnp.einsum("prqs,rs->pq", eri_j, pb)
        e = e - 0.5 * jnp.einsum("pq,pq->", pa, vka)
        e = e - 0.5 * jnp.einsum("pq,pq->", pb, vkb)
        e = e + _cpp_energy_all(mf, geom, pa, pb)
        return e + enuc

    return energy, pairs


def orbital_hessian(mf, mo=None, occ=None):
    """Exact ROHF+CPP orbital Hessian at the current MOs.

    Returns ``(hessian, gradient, pairs)`` where ``hessian`` and
    ``gradient`` are in the ``pairs`` parameterization.
    """
    energy, pairs = energy_functional(mf, mo, occ)
    x0 = jnp.zeros(len(pairs))
    grad = np.asarray(jax.grad(energy)(x0))
    hess = np.asarray(jax.hessian(energy)(x0))
    return 0.5 * (hess + hess.T), grad, pairs


def nuclear_hessian(mf, mo=None, occ=None, delta=1.0e-3):
    """ROHF+CPP nuclear Hessian (Cartesian, 3N x 3N).

    The skeleton S = d2E/dR2 and the mixed M = d2E/dR dX are finite
    differences of the JAX energy functional with the S-metric
    parameterization (so the overlap/Pulay terms are included); the
    orbital response is the analytic H_XX from :func:`orbital_hessian`:

        H_nuc = S - M^T H_XX^{-1} M.
    """
    from cppgrad.scf_cpp import CPP_ROHF

    mo = np.asarray(mf.mo_coeff if mo is None else mo)
    occ = np.asarray(mf.mo_occ if occ is None else occ)
    geom0 = np.asarray(mf.mol.atom_coords(unit="Bohr"))
    s0 = mf.mol.intor("int1e_ovlp")
    hess_xx, _, pairs = orbital_hessian(mf, mo, occ)
    npar = len(pairs)

    def mf_at(coords):
        mol = mf.mol.copy()
        mol.set_geom_(np.asarray(coords), unit="Bohr")
        mol.build()
        params = mf.cpp_params_list
        params = params[0] if len(params) == 1 else list(params)
        return CPP_ROHF(mol, params, 0, mf.core_indices, mf.charges,
                        centers=mf.centers)

    def energy_at(coords):
        energy, _ = energy_functional(mf_at(coords), mo=mo, occ=occ,
                                      s_metric=True, s0=s0)
        return float(energy(jnp.zeros(npar)))

    def gradx_at(coords):
        energy, _ = energy_functional(mf_at(coords), mo=mo, occ=occ,
                                      s_metric=True, s0=s0)
        return np.asarray(jax.grad(energy)(jnp.zeros(npar)))

    ndof = 3 * mf.mol.natm
    base = geom0.copy()
    e0 = energy_at(base)
    skel = np.zeros((ndof, ndof))
    for a in range(ndof):
        for b in range(a, ndof):
            if a == b:
                cp = base.copy(); cp[a // 3, a % 3] += delta
                cm = base.copy(); cm[a // 3, a % 3] -= delta
                val = (energy_at(cp) - 2.0 * e0 + energy_at(cm)) / delta ** 2
            else:
                def shifted(da, db):
                    c = base.copy()
                    for d in (da, db):
                        if d >= 0:
                            c[d // 3, d % 3] += delta
                        else:
                            d = -d
                            c[d // 3, d % 3] -= delta
                    return energy_at(c)
                epp = shifted(a, b)
                epm = shifted(a, -b)
                emp = shifted(-a, b)
                emm = shifted(-a, -b)
                val = (epp - epm - emp + emm) / (4.0 * delta ** 2)
            skel[a, b] = skel[b, a] = val

    mixed = np.zeros((ndof, npar))
    for a in range(ndof):
        cp = base.copy(); cp[a // 3, a % 3] += delta
        cm = base.copy(); cm[a // 3, a % 3] -= delta
        mixed[a] = (gradx_at(cp) - gradx_at(cm)) / (2.0 * delta)
    return skel - mixed @ np.linalg.solve(hess_xx, mixed.T)


def bond_curvature(mf, delta=1.0e-3):
    """Bond-stretch curvature d2E/dR2 for a diatomic along z.

    Uses the S-metric energy functional and the analytic orbital Hessian:
    k = S_vv - M_v H_XX^{-1} M_v with v the unit bond-stretch direction
    (atom 0: -z/2, atom 1: +z/2).
    """
    from cppgrad.scf_cpp import CPP_ROHF

    mo = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    base = np.asarray(mf.mol.atom_coords(unit="Bohr"))
    s0 = mf.mol.intor("int1e_ovlp")
    hess_xx, _, pairs = orbital_hessian(mf, mo, occ)
    npar = len(pairs)

    def mf_at(coords):
        mol = mf.mol.copy()
        mol.set_geom_(np.asarray(coords), unit="Bohr")
        mol.build()
        params = mf.cpp_params_list
        params = params[0] if len(params) == 1 else list(params)
        return CPP_ROHF(mol, params, 0, mf.core_indices, mf.charges,
                        centers=mf.centers)

    def energy_at(coords):
        energy, _ = energy_functional(mf_at(coords), mo=mo, occ=occ,
                                      s_metric=True, s0=s0)
        return float(energy(jnp.zeros(npar)))

    def gradx_at(coords):
        energy, _ = energy_functional(mf_at(coords), mo=mo, occ=occ,
                                      s_metric=True, s0=s0)
        return np.asarray(jax.grad(energy)(jnp.zeros(npar)))

    def shift(t):
        c = base.copy()
        c[0, 2] -= 0.5 * t
        c[1, 2] += 0.5 * t
        return c

    e0 = energy_at(base)
    skel = (energy_at(shift(delta)) - 2.0 * e0
            + energy_at(shift(-delta))) / delta ** 2
    mixed = (gradx_at(shift(delta)) - gradx_at(shift(-delta))) / (2.0 * delta)
    return skel - float(mixed @ np.linalg.solve(hess_xx, mixed))
