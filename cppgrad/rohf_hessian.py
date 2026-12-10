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

The nuclear Hessian and frequencies require the geometric derivatives of
the AO integrals and the CPHF solve; they are not part of this module yet.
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


def energy_functional(mf, mo=None, occ=None):
    """Return (energy(x), pairs) for the ROHF+CPP energy functional."""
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

    def unpack(x):
        xm = jnp.zeros((nmo, nmo))
        for k, (i, a) in enumerate(pairs):
            xm = xm.at[a, i].set(x[k])
            xm = xm.at[i, a].set(-x[k])
        return xm

    def energy(x):
        c = c0 @ expm(unpack(x))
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
