"""Chunked and eager CPP AO-matrix kernels.

Motivation
----------
``cppgrad.core.ao_matrices`` builds the full ``u`` (3, nao, nao) and ``u2``
matrices inside one jitted function.  The traced graph grows with the number
of shell pairs, primitive pairs and AO pairs, so XLA compilation of a
multi-atom basis (def2-SVP ZnCl2, UF6) costs tens of minutes and 17-31 GB.

This module keeps the same public results but computes small blocks:

* ``ao_matrices_chunked``: one shell-pair block at a time.  A block is
  further split over primitive pairs (``pair_chunk``): low angular momentum
  uses groups of four primitive pairs; f/g/h pairs use one at a time.  The
  jitted kernel therefore has the graph of a small block, not of the whole
  molecule.
* ``ao_matrices_eager``: the frozen core implementation executed with
  ``jax.disable_jit()``.  No XLA compilation at all; slower but runnable for
  any size.
* ``install``: monkey-patches ``cppgrad.core.ao_matrices`` and
  ``cppgrad.scf_cpp.ao_matrices`` so that the existing SCF, energy, Fock and
  gradient code uses the new kernel without changing ``core.py``.

The frozen paper path (``core.ao_matrices``) is not modified; it remains the
reference used for validation.
"""

import numpy as np

import jax
import jax.numpy as jnp

from cppgrad.core import batch_sderivs, poly_coeffs, _moment_cube

import cppgrad.core as _core

_ORIG = _core.ao_matrices


def _shell_data(basis):
    """Per-shell local AO tables: comps, contraction index, norms, exps."""
    shell_aos = {}
    for mu, (sa, ica, comp, idx) in enumerate(basis.aos):
        shell_aos.setdefault(sa, []).append((mu, ica, comp, idx))
    data = []
    for sa, sh in enumerate(basis.shells):
        entries = sorted(shell_aos.get(sa, []), key=lambda t: t[0])
        comps = tuple(tuple(int(x) for x in e[2]) for e in entries)
        ictr = tuple(int(e[1]) for e in entries)
        norms = tuple(float(basis.norms[sa][e[1]]) for e in entries)
        idx = tuple(int(e[3]) for e in entries)
        data.append({
            "comps": comps, "ictr": ictr, "norms": norms, "idx": idx,
            "l": int(sh.l), "exps": np.asarray(sh.exps, dtype=float),
            "coeffs": np.asarray(sh.coeffs, dtype=float),
            "np": int(sh.exps.shape[0]), "nc": int(sh.coeffs.shape[0]),
            "nao": len(entries),
        })
    return data


def _make_block(comps_a, comps_b, ictr_a, ictr_b, la, lb, pc):
    """Build a jitted block kernel for at most ``pc`` primitive pairs.

    ``ca``/``cb`` are precomputed coefficient tables (nao, pc); the kernel
    does not need the raw shell coefficients.  ``mask`` zeroes padded pairs.
    """
    lsum = la + lb
    ns = lsum + 1
    nao_a = len(comps_a)
    nao_b = len(comps_b)
    mu_arr = np.repeat(np.arange(nao_a), nao_b).astype(np.int32)
    nu_arr = np.tile(np.arange(nao_b), nao_a).astype(np.int32)
    pairs = [(comps_a[mu], comps_b[nu]) for mu in range(nao_a)
             for nu in range(nao_b)]

    def block(center, a, b, ea, eb, ca_all, cb_all, norms_a, norms_b,
              alpha, lam, n, mask):
        p = ea + eb
        ab2 = jnp.sum((a - b) ** 2)
        pvec = (ea[:, None] * a[None, :] + eb[:, None] * b[None, :]) \
            / p[:, None]
        qvec = pvec - center
        kfac = jnp.exp(-ea * eb * ab2 / p)
        s = jnp.einsum("ij,ij->i", qvec, qvec)
        lam_arr = jnp.full_like(p, lam)
        n_arr = jnp.full_like(p, n)
        d_field = batch_sderivs(p, s, lam_arr, n_arr, "field", lsum + 1)
        d_sq = batch_sderivs(p, s, lam_arr, n_arr, "sq", lsum)

        u = jnp.zeros((3, nao_a, nao_b), dtype=jnp.float64)
        u2 = jnp.zeros((nao_a, nao_b), dtype=jnp.float64)
        for k in range(pc):
            p_k = p[k]
            q_k = qvec[k]
            pvec_k = pvec[k]
            fjs = tuple(d[k] for d in d_field)
            sjs = tuple(d[k] for d in d_sq)
            m_field = _moment_cube(fjs, p_k, q_k, lsum + 1)
            m_sq = _moment_cube(sjs, p_k, q_k, lsum)

            cx_rows = []
            cy_rows = []
            cz_rows = []
            for comp_a, comp_b in pairs:
                cx_rows.append(jnp.pad(
                    poly_coeffs(comp_a[0], comp_b[0],
                                pvec_k[0], a[0], b[0]),
                    (0, ns - (comp_a[0] + comp_b[0] + 1))))
                cy_rows.append(jnp.pad(
                    poly_coeffs(comp_a[1], comp_b[1],
                                pvec_k[1], a[1], b[1]),
                    (0, ns - (comp_a[1] + comp_b[1] + 1))))
                cz_rows.append(jnp.pad(
                    poly_coeffs(comp_a[2], comp_b[2],
                                pvec_k[2], a[2], b[2]),
                    (0, ns - (comp_a[2] + comp_b[2] + 1))))
            cx = jnp.stack(cx_rows)
            cy = jnp.stack(cy_rows)
            cz = jnp.stack(cz_rows)

            base = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz,
                              m_field[:ns, :ns, :ns])
            sx = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz,
                            m_field[1:ns + 1, :ns, :ns])
            sy = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz,
                            m_field[:ns, 1:ns + 1, :ns])
            sz = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz,
                            m_field[:ns, :ns, 1:ns + 1])
            sqv = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz, m_sq)

            ca = ca_all[:, k]
            cb = cb_all[:, k]
            pref = (norms_a[mu_arr] * norms_b[nu_arr]
                    * ca[mu_arr] * cb[nu_arr] * kfac[k] * mask[k])
            fvals = jnp.stack([
                sx + q_k[0] * base,
                sy + q_k[1] * base,
                sz + q_k[2] * base,
            ], axis=1)
            u = u.at[:, mu_arr, nu_arr].add(
                (pref[:, None] * fvals).T)
            u2 = u2.at[mu_arr, nu_arr].add(pref * sqv)
        return u, u2

    return jax.jit(block)


_BLOCK_CACHE = {}


def _block_key(da, db, pc):
    return (
        da["l"], db["l"], da["nao"], db["nao"], pc,
        da["comps"], db["comps"], da["ictr"], db["ictr"],
    )


def _get_block(da, db, pc):
    key = _block_key(da, db, pc)
    fn = _BLOCK_CACHE.get(key)
    if fn is None:
        fn = _make_block(da["comps"], db["comps"], da["ictr"], db["ictr"],
                         da["l"], db["l"], pc)
        _BLOCK_CACHE[key] = fn
    return fn


def _pair_chunk(la, lb, default=4):
    """Primitive-pair batch size: small for high angular momentum."""
    return 1 if (la + lb) >= 5 else default


def ao_matrices_chunked(geometry, basis, cpp_center, alpha, lam, n,
                        core_cutoff=None, pair_chunk=None):
    """Shell-pair + primitive-pair chunked u/u2 (same as core.ao_matrices)."""
    nao = len(basis.aos)
    center = jnp.asarray(geometry[cpp_center])
    geom = jnp.asarray(geometry)
    data = _shell_data(basis)
    u = jnp.zeros((3, nao, nao), dtype=jnp.float64)
    u2 = jnp.zeros((nao, nao), dtype=jnp.float64)
    for sa, da in enumerate(data):
        a = geom[basis.shells[sa].atom]
        idx_a = jnp.asarray(da["idx"], dtype=jnp.int32)
        exps_a = np.asarray(da["exps"])
        coeffs_a = np.asarray(da["coeffs"])
        ictr_a = np.asarray(da["ictr"], dtype=np.int64)
        norms_a = jnp.asarray(da["norms"])
        for sb, db in enumerate(data):
            b = geom[basis.shells[sb].atom]
            pc = (_pair_chunk(da["l"], db["l"]) if pair_chunk is None
                  else pair_chunk)
            fn = _get_block(da, db, pc)
            idx_b = jnp.asarray(db["idx"], dtype=jnp.int32)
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
                ub, u2b = fn(
                    center, a, b, ea, eb, ca, cb, norms_a, norms_b,
                    jnp.float64(alpha), jnp.float64(lam), jnp.float64(n),
                    jnp.asarray(mask),
                )
                u = u.at[:, idx_a[:, None], idx_b[None, :]].add(ub)
                u2 = u2.at[idx_a[:, None], idx_b[None, :]].add(u2b)
    return u, u2


def ao_matrices_eager(geometry, basis, cpp_center, alpha, lam, n,
                      core_cutoff=None):
    """Frozen core kernel executed without XLA compilation."""
    with jax.disable_jit():
        return _ORIG(geometry, basis, cpp_center, alpha, lam, n,
                     core_cutoff)


_INSTALLED = {}


def install(mode="auto", threshold=60):
    """Patch the SCF/energy call sites to use the new kernels.

    mode: ``chunked``, ``eager`` or ``auto`` (chunked below ``threshold``
    AO, eager at or above it).  Returns a restore function.
    """
    if _INSTALLED:
        return _INSTALLED["restore"]
    import cppgrad.core as core
    import cppgrad.scf_cpp as scf_cpp

    orig_core = core.ao_matrices
    orig_scf = scf_cpp.ao_matrices

    def dispatch(geometry, basis, cpp_center, alpha, lam, n,
                 core_cutoff=None):
        nao = len(basis.aos)
        if mode == "eager" or (mode == "auto" and nao >= threshold):
            return ao_matrices_eager(geometry, basis, cpp_center, alpha,
                                     lam, n, core_cutoff)
        return ao_matrices_chunked(geometry, basis, cpp_center, alpha, lam,
                                   n, core_cutoff)

    core.ao_matrices = dispatch
    scf_cpp.ao_matrices = dispatch

    def restore():
        core.ao_matrices = orig_core
        scf_cpp.ao_matrices = orig_scf
        _INSTALLED.clear()

    _INSTALLED["restore"] = restore
    return restore
