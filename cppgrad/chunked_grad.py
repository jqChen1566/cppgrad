"""Chunked gradient of the CPP energy at fixed density.

The forward ``u``/``u2`` matrices come from
``cppgrad.chunked.ao_matrices_chunked``.  The derivative of the CPP energy
with respect to ``u``, ``u2`` and the core field is analytic.  The geometry
derivative of each shell-pair block is a central difference of the compiled
block kernel, so no global differentiation graph is constructed; this keeps
the memory and compilation cost of large AO spaces bounded.
"""
import numpy as np
import jax
import jax.numpy as jnp

from cppgrad.chunked import _shell_data, _get_block, _pair_chunk, \
    ao_matrices_chunked
from cppgrad.core import core_field


def ao_matrices_chunked_with_grad(geometry, basis, cpp_center, alpha, lam, n,
                                  pair_chunk=None, u=None, u2=None, h=1e-4):
    """Return ``u``, ``u2``, ``du``, ``du2``.

    ``du[..., atom, coord]`` and ``du2[..., atom, coord]`` are the geometry
    derivatives of the block integrals.  They are central differences of each
    compiled block kernel with step ``h`` (bohr).
    """
    if u is None or u2 is None:
        u, u2 = ao_matrices_chunked(geometry, basis, cpp_center, alpha, lam,
                                    n, pair_chunk=pair_chunk)
    nao = len(basis.aos)
    geom = jnp.asarray(geometry)
    natm = geom.shape[0]
    center = geom[cpp_center]
    data = _shell_data(basis)
    du = np.zeros((3, nao, nao, natm, 3), dtype=np.float64)
    du2 = np.zeros((nao, nao, natm, 3), dtype=np.float64)
    for sa, da in enumerate(data):
        atom_a = int(basis.shells[sa].atom)
        a = geom[atom_a]
        idx_a = np.asarray(da["idx"], dtype=np.int64)
        exps_a = np.asarray(da["exps"])
        coeffs_a = np.asarray(da["coeffs"])
        ictr_a = np.asarray(da["ictr"], dtype=np.int64)
        norms_a = jnp.asarray(da["norms"])
        for sb, db in enumerate(data):
            atom_b = int(basis.shells[sb].atom)
            b = geom[atom_b]
            pc = (_pair_chunk(da["l"], db["l"]) if pair_chunk is None
                  else pair_chunk)
            fn = _get_block(da, db, pc)
            idx_b = np.asarray(db["idx"], dtype=np.int64)
            exps_b = np.asarray(db["exps"])
            coeffs_b = np.asarray(db["coeffs"])
            ictr_b = np.asarray(db["ictr"], dtype=np.int64)
            norms_b = jnp.asarray(db["norms"])
            npair = da["np"] * db["np"]
            for start in range(0, npair, pc):
                k = np.arange(start, min(start + pc, npair))
                ia = k // db["np"]
                ib = k % db["np"]
                nvalid = len(k)
                if nvalid < pc:
                    ia = np.concatenate([ia, np.zeros(pc - nvalid, int)])
                    ib = np.concatenate([ib, np.zeros(pc - nvalid, int)])
                mask = np.zeros(pc)
                mask[:nvalid] = 1.0
                ea = jnp.asarray(exps_a[ia])
                eb = jnp.asarray(exps_b[ib])
                ca = jnp.asarray(coeffs_a[ictr_a[:, None], ia[None, :]])
                cb = jnp.asarray(coeffs_b[ictr_b[:, None], ib[None, :]])
                base = [center, a, b]
                atoms = [cpp_center, atom_a, atom_b]
                for slot in range(3):
                    for c in range(3):
                        vu = []
                        vu2 = []
                        for sgn in (+1.0, -1.0):
                            vecs = list(base)
                            v = np.asarray(vecs[slot], dtype=float).copy()
                            v[c] += sgn * h
                            vecs[slot] = jnp.asarray(v)
                            ub, u2b = fn(vecs[0], vecs[1], vecs[2], ea, eb,
                                         ca, cb, norms_a, norms_b,
                                         jnp.float64(alpha), jnp.float64(lam),
                                         jnp.float64(n), jnp.asarray(mask))
                            vu.append(np.asarray(ub))
                            vu2.append(np.asarray(u2b))
                        du[:, idx_a[:, None], idx_b[None, :],
                           atoms[slot], c] += (vu[0] - vu[1]) / (2.0 * h)
                        du2[idx_a[:, None], idx_b[None, :],
                            atoms[slot], c] += (vu2[0] - vu2[1]) / (2.0 * h)
    return u, u2, du, du2


def cpp_gradient_chunked(geometry, dm_alpha, dm_beta, basis, cpp_center,
                         alpha, lam, n, core_indices, charges,
                         delta_c=None, n_c=None, pair_chunk=None):
    """Geometry gradient of the CPP energy at fixed density.

    ``dm_alpha`` and ``dm_beta`` are the spin density matrices and
    ``charges`` are the core charges entering the core field.
    """
    geometry = jnp.asarray(geometry)
    u, u2, du, du2 = ao_matrices_chunked_with_grad(
        geometry, basis, cpp_center, alpha, lam, n, pair_chunk=pair_chunk)
    u = np.asarray(u)
    du = np.asarray(du)
    du2 = np.asarray(du2)
    dm_a = np.asarray(dm_alpha)
    dm_b = np.asarray(dm_beta)
    P = dm_a + dm_b
    tr_u = np.einsum("mn,xnm->x", P, u)
    fcore = np.asarray(core_field(geometry, cpp_center, core_indices,
                                  charges, delta_c, n_c))
    field = fcore - tr_u
    G_u = alpha * (field[:, None, None] * P[None, :, :]
                   + np.einsum("mk,xkl,ln->xmn", dm_a, u, dm_a)
                   + np.einsum("mk,xkl,ln->xmn", dm_b, u, dm_b))
    G_u2 = -0.5 * alpha * P
    grad = (np.einsum("xmn,xmnab->ab", G_u, du)
            + np.einsum("mn,mnab->ab", G_u2, du2))
    if delta_c is None and n_c is None:
        def fc(g):
            return core_field(g, cpp_center, core_indices, charges)
    else:
        def fc(g):
            return core_field(g, cpp_center, core_indices, charges,
                              delta_c, n_c)
    dfc = np.asarray(jax.jacfwd(fc)(geometry))
    grad += -alpha * np.einsum("x,xab->ab", field, dfc)
    return grad
