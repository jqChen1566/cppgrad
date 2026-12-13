import math
from functools import lru_cache

import jax
from jax.experimental import jet

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

CART_COMPONENTS = {
    0: [(0, 0, 0)],
    1: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    2: [(2, 0, 0), (1, 1, 0), (1, 0, 1), (0, 2, 0), (0, 1, 1), (0, 0, 2)],
    3: [
        (3, 0, 0),
        (2, 1, 0),
        (2, 0, 1),
        (1, 2, 0),
        (1, 1, 1),
        (1, 0, 2),
        (0, 3, 0),
        (0, 2, 1),
        (0, 1, 2),
        (0, 0, 3),
    ],
    4: [
        (4, 0, 0),
        (3, 1, 0),
        (3, 0, 1),
        (2, 2, 0),
        (2, 1, 1),
        (2, 0, 2),
        (1, 3, 0),
        (1, 2, 1),
        (1, 1, 2),
        (1, 0, 3),
        (0, 4, 0),
        (0, 3, 1),
        (0, 2, 2),
        (0, 1, 3),
        (0, 0, 4),
    ],
}

T_MAX = 40.0
REG_EPS = 1.0e-8
N_QUAD = 400

_QUAD_T, _QUAD_W = np.polynomial.legendre.leggauss(N_QUAD)
_QUAD_T = 0.5 * (_QUAD_T + 1.0) * T_MAX
_QUAD_W = 0.5 * _QUAD_W * T_MAX
QUAD_T = jnp.asarray(_QUAD_T)
QUAD_W = jnp.asarray(_QUAD_W)


def _overlap_1d(l1, l2, alpha, beta, a, b):
    """One-dimensional overlap of two primitive Cartesian Gaussians."""
    p = alpha + beta
    pa = (alpha * a + beta * b) / p
    total = 0.0
    for i in range(l1 + 1):
        for j in range(l2 + 1):
            n = i + j
            coeff = (
                math.comb(l1, i)
                * math.comb(l2, j)
                * (pa - a) ** (l1 - i)
                * (pa - b) ** (l2 - j)
            )
            if n % 2 == 0:
                moment = math.sqrt(math.pi / p) * _double_factorial(n - 1) / (2.0 * p) ** (n / 2)
                total += coeff * moment
    return math.exp(-alpha * beta * (a - b) ** 2 / p) * total


def _double_factorial(n):
    if n <= 0:
        return 1.0
    out = 1.0
    while n > 0:
        out *= n
        n -= 2
    return out


class Shell:
    def __init__(self, atom, l, exps, coeffs):
        self.atom = atom
        self.l = l
        self.exps = np.asarray(exps, dtype=np.float64)
        self.coeffs = np.atleast_2d(np.asarray(coeffs, dtype=np.float64))

    def contraction_norm(self, center, ictr):
        # PySCF/libcint normalizes s and p Cartesian functions individually and
        # uses radial normalization for l >= 2, so the d and f components keep
        # the angular factors of the Cartesian Gaussian.
        comp = CART_COMPONENTS[self.l][0]
        coeffs = self.coeffs[ictr]
        total = 0.0
        for i, (ai, ci) in enumerate(zip(self.exps, coeffs)):
            for j, (aj, cj) in enumerate(zip(self.exps, coeffs)):
                ov = 1.0
                for axis in range(3):
                    ov *= _overlap_1d(
                        comp[axis], comp[axis], ai, aj, center[axis], center[axis]
                    )
                total += ci * cj * ov
        norm = 1.0 / math.sqrt(total)
        if self.l >= 2:
            norm *= math.sqrt(4.0 * math.pi / (2 * self.l + 1))
        return norm


class Basis:
    def __init__(self, atoms, shells, aos, cart2sph=None):
        self.atoms = np.asarray(atoms, dtype=np.float64)
        self.shells = shells
        self.aos = aos
        self.cart2sph = None if cart2sph is None else np.asarray(cart2sph)
        self.spherical = self.cart2sph is not None
        self.norms = [
            [
                sh.contraction_norm(self.atoms[sh.atom], ic)
                for ic in range(sh.coeffs.shape[0])
            ]
            for sh in shells
        ]


def extract_basis(mol):
    atoms = mol.atom_coords(unit="Bohr")
    bas = mol._bas
    env = mol._env
    shells = []
    for s in range(mol.nbas):
        atom = int(bas[s, 0])
        l = int(bas[s, 1])
        nprim = int(bas[s, 2])
        nctr = int(bas[s, 3])
        ptr_exp = int(bas[s, 5])
        ptr_coeff = int(bas[s, 6])
        exps = env[ptr_exp : ptr_exp + nprim]
        coeffs = env[ptr_coeff : ptr_coeff + nprim * nctr].reshape(nctr, nprim)
        shells.append(Shell(atom, l, exps, coeffs))
    ao_loc = [0]
    for sh in shells:
        ao_loc.append(ao_loc[-1] + len(CART_COMPONENTS[sh.l])
                      * sh.coeffs.shape[0])
    aos = []
    for s, sh in enumerate(shells):
        comps = CART_COMPONENTS[sh.l]
        start = ao_loc[s]
        for ic in range(sh.coeffs.shape[0]):
            for k, comp in enumerate(comps):
                aos.append((s, ic, comp, start + ic * len(comps) + k))
    if getattr(mol, "cart", True):
        if len(aos) != mol.nao:
            raise ValueError("AO mapping mismatch")
        cart2sph = None
    else:
        cart2sph = np.asarray(mol.cart2sph_coeff())
        if len(aos) != cart2sph.shape[0]:
            raise ValueError("AO mapping mismatch")
    return Basis(atoms, shells, aos, cart2sph=cart2sph)


def poly_coeffs(l1, l2, p_coord, a_coord, b_coord):
    """Coefficients of (x-A)^l1 (x-B)^l2 in powers of (x-P)."""
    c = jnp.zeros(l1 + l2 + 1, dtype=jnp.float64)
    for i in range(l1 + 1):
        for j in range(l2 + 1):
            n = i + j
            coeff = (
                math.comb(l1, i)
                * math.comb(l2, j)
                * (p_coord - a_coord) ** (l1 - i)
                * (p_coord - b_coord) ** (l2 - j)
            )
            c = c.at[n].add(coeff)
    return c


def _gaussian_ratio(p, qn, qn2, u):
    """Two-center Gaussian difference divided by 4 p qn u.

    The series expansion is used for small (2 p qn u)^2 to avoid the
    cancellation of the direct difference and to keep all Q derivatives finite
    at Q = 0.  The series is evaluated in qn^2 to avoid the sqrt(q^2 + eps)
    high-order derivative cancellation.
    """
    z2 = 4.0 * p * p * qn2 * u * u
    series = jnp.ones_like(z2)
    term = jnp.ones_like(z2)
    for k in range(1, 13):
        term = term * z2 / ((2 * k) * (2 * k + 1))
        series = series + term
    series_ratio = jnp.exp(-p * (qn2 + u * u)) * series
    num = jnp.exp(-p * (qn - u) ** 2) - jnp.exp(-p * (qn + u) ** 2)
    den = 4.0 * p * qn * u
    den_safe = jnp.where(den != 0.0, den, 1.0)
    direct = num / den_safe
    return jnp.where(z2 < 1.0, series_ratio, direct)


def radial_j_field(p, qvec, lam, n):
    """J for f(u) = (1-exp(-lam u^2))^n / u^3."""
    qn2 = jnp.dot(qvec, qvec) + 1.0e-24
    qn = jnp.sqrt(qn2)
    u = QUAD_T / jnp.sqrt(p)
    u2 = u * u + jnp.where(
        jnp.not_equal(n, jnp.round(n)), REG_EPS * REG_EPS, 0.0)
    fcut = (1.0 - jnp.exp(-lam * u2)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * jnp.sum(QUAD_W * fcut / (u * jnp.sqrt(p)) * ratio)


def radial_j_sq(p, qvec, lam, n):
    """J for f(u) = (1-exp(-lam u^2))^(2n) / u^4."""
    qn2 = jnp.dot(qvec, qvec) + 1.0e-24
    qn = jnp.sqrt(qn2)
    u = QUAD_T / jnp.sqrt(p)
    u2 = u * u + jnp.where(
        jnp.not_equal(n, jnp.round(n)), REG_EPS * REG_EPS, 0.0)
    fcut = (1.0 - jnp.exp(-lam * u2)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * p ** (-0.5) * jnp.sum(QUAD_W * fcut * fcut / (u * u) * ratio)


# ---------------------------------------------------------------------------
# Radial-derivative path for high angular momentum
#
# J depends on q only through s = q.q.  Cartesian derivatives of a radial
# function are sums over index pairings,
#   D^m J = sum_pairs [prod delta] [prod q_unpaired] 2^(|m|-K) d^(|m|-K)J/ds^...
# so only scalar s-derivatives are needed.  This avoids the 3^degree tensor
# produced by nested jacfwd, which is prohibitive for g-g (degree 9).
# ---------------------------------------------------------------------------

def _j_field_s(p, s, lam, n):
    """radial_j_field written as a function of s = q.q."""
    qn2 = s + 1.0e-24
    qn = jnp.sqrt(qn2)
    u = QUAD_T / jnp.sqrt(p)
    u2 = u * u + jnp.where(
        jnp.not_equal(n, jnp.round(n)), REG_EPS * REG_EPS, 0.0)
    fcut = (1.0 - jnp.exp(-lam * u2)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * jnp.sum(QUAD_W * fcut / (u * jnp.sqrt(p)) * ratio)


def _j_sq_s(p, s, lam, n):
    """radial_j_sq written as a function of s = q.q."""
    qn2 = s + 1.0e-24
    qn = jnp.sqrt(qn2)
    u = QUAD_T / jnp.sqrt(p)
    u2 = u * u + jnp.where(
        jnp.not_equal(n, jnp.round(n)), REG_EPS * REG_EPS, 0.0)
    fcut = (1.0 - jnp.exp(-lam * u2)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * p ** (-0.5) * jnp.sum(QUAD_W * fcut * fcut / (u * u) * ratio)


@lru_cache(maxsize=None)
def _batch_sfuncs(kind, max_deg):
    """Taylor-mode derivatives of J(s), orders 0 .. max_deg.

    ``jax.experimental.jet`` computes all scalar s-derivatives in one
    forward pass.  The previous nested ``jax.grad`` tower produced a graph
    whose size grew combinatorially with the order (9th order for g-g was
    not compilable in acceptable time or memory).
    """
    func = _j_field_s if kind == "field" else _j_sq_s
    if max_deg == 0:
        def element(p, s, lam, n):
            return (func(p, s, lam, n),)
    else:
        series_arg = tuple([1.0] + [0.0] * (max_deg - 1))

        def element(p, s, lam, n):
            def f(x):
                return func(p, x, lam, n)

            prim, series = jet.jet(f, (s,), (series_arg,))
            return (prim,) + tuple(series)

    return jax.jit(jax.vmap(element))


def batch_sderivs(p_arr, s_arr, lam_arr, n_arr, kind, max_deg):
    """Scalar s-derivatives of J, orders 0 .. max_deg."""
    return tuple(_batch_sfuncs(kind, max_deg)(p_arr, s_arr, lam_arr, n_arr))


@lru_cache(maxsize=None)
def _geom_sderivs_kernel(kind, max_deg):
    """Custom-VJP kernel for the s-derivatives of one (kind, order) group.

    The forward value is identical to :func:`batch_sderivs`.  Reverse-mode
    geometry differentiation must not traverse the 400-point quadrature or
    the K = 12 series; since J depends on the geometry only through
    ``s = |Q|^2`` and ``dJ^(k)/ds = J^(k+1)``, the backward is a dot product
    of the incoming cotangents with one higher derivative order, which the
    forward already produces in the same Taylor pass.  The cotangents with
    respect to p, lam and n are zero: this rule is for nuclear coordinates
    only (the parameter-gradient path keeps the plain kernel).
    """

    def primal(p_arr, s_arr, lam_arr, n_arr):
        return batch_sderivs(p_arr, s_arr, lam_arr, n_arr, kind, max_deg)

    def fwd(p_arr, s_arr, lam_arr, n_arr):
        derivs = batch_sderivs(
            p_arr, s_arr, lam_arr, n_arr, kind, max_deg + 1,
        )
        return derivs[: max_deg + 1], derivs

    def bwd(residuals, cotangents):
        ds = jnp.zeros_like(residuals[0])
        for order in range(max_deg + 1):
            cotangent = cotangents[order]
            if cotangent is not None:
                ds = ds + cotangent * residuals[order + 1]
        zeros = jnp.zeros_like(ds)
        return zeros, ds, zeros, zeros

    kernel = jax.custom_vjp(primal)
    kernel.defvjp(fwd, bwd)
    return kernel


def _batch_sderivs_geom(p_arr, s_arr, lam_arr, n_arr, kind, max_deg):
    return _geom_sderivs_kernel(kind, max_deg)(p_arr, s_arr, lam_arr, n_arr)


def _dmoment(js, powers, qvec):
    """Cartesian derivative D^m J from scalar s-derivatives."""
    mx, my, mz = powers
    deg = mx + my + mz
    out = jnp.zeros((), dtype=jnp.float64)
    for kx in range(mx // 2 + 1):
        cx = math.comb(mx, 2 * kx) * _double_factorial(2 * kx - 1)
        for ky in range(my // 2 + 1):
            cy = math.comb(my, 2 * ky) * _double_factorial(2 * ky - 1)
            for kz in range(mz // 2 + 1):
                cz = math.comb(mz, 2 * kz) * _double_factorial(2 * kz - 1)
                npair = kx + ky + kz
                qfac = (
                    qvec[0] ** (mx - 2 * kx)
                    * qvec[1] ** (my - 2 * ky)
                    * qvec[2] ** (mz - 2 * kz)
                )
                out = out + (
                    cx * cy * cz * qfac * 2.0 ** (deg - npair) * js[deg - npair]
                )
    return out


def _moment_s(js, powers, p, qvec):
    """Moment of s^n against the kernel from scalar s-derivatives."""
    nx, ny, nz = powers
    total_deg = nx + ny + nz
    out = jnp.zeros((), dtype=jnp.float64)
    for kx in range(nx // 2 + 1):
        cx = math.comb(nx, 2 * kx) * _double_factorial(2 * kx - 1)
        for ky in range(ny // 2 + 1):
            cy = math.comb(ny, 2 * ky) * _double_factorial(2 * ky - 1)
            for kz in range(nz // 2 + 1):
                cz = math.comb(nz, 2 * kz) * _double_factorial(2 * kz - 1)
                mx = nx - 2 * kx
                my = ny - 2 * ky
                mz = nz - 2 * kz
                val = _dmoment(js, (mx, my, mz), qvec)
                out = out + (
                    cx * cy * cz * val
                    / (2.0 * p) ** (total_deg - kx - ky - kz)
                )
    return out


def _primitive_field_s(pvec, qvec, p, js, comp_a, comp_b, a, b):
    cx = poly_coeffs(comp_a[0], comp_b[0], pvec[0], a[0], b[0])
    cy = poly_coeffs(comp_a[1], comp_b[1], pvec[1], a[1], b[1])
    cz = poly_coeffs(comp_a[2], comp_b[2], pvec[2], a[2], b[2])
    out = jnp.zeros(3, dtype=jnp.float64)
    for nx in range(len(cx)):
        for ny in range(len(cy)):
            for nz in range(len(cz)):
                coeff = cx[nx] * cy[ny] * cz[nz]
                base = _moment_s(js, (nx, ny, nz), p, qvec)
                for axis in range(3):
                    shifted = [nx, ny, nz]
                    shifted[axis] += 1
                    out = out.at[axis].add(
                        coeff * (_moment_s(js, tuple(shifted), p, qvec)
                                 + qvec[axis] * base)
                    )
    return out


def _primitive_sq_s(pvec, qvec, p, js, comp_a, comp_b, a, b):
    cx = poly_coeffs(comp_a[0], comp_b[0], pvec[0], a[0], b[0])
    cy = poly_coeffs(comp_a[1], comp_b[1], pvec[1], a[1], b[1])
    cz = poly_coeffs(comp_a[2], comp_b[2], pvec[2], a[2], b[2])
    out = jnp.zeros((), dtype=jnp.float64)
    for nx in range(len(cx)):
        for ny in range(len(cy)):
            for nz in range(len(cz)):
                coeff = cx[nx] * cy[ny] * cz[nz]
                out = out + coeff * _moment_s(js, (nx, ny, nz), p, qvec)
    return out


@lru_cache(maxsize=None)
def _multi_index_table(max_deg):
    idx = []
    for nx in range(max_deg + 1):
        for ny in range(max_deg + 1 - nx):
            for nz in range(max_deg + 1 - nx - ny):
                idx.append((nx, ny, nz))
    pos = {m: i for i, m in enumerate(idx)}
    arr = np.asarray(idx, dtype=np.int64)
    return tuple(idx), pos, arr


@lru_cache(maxsize=None)
def _multi_index_arrays(max_deg):
    _, _, arr = _multi_index_table(max_deg)
    return arr[:, 0].copy(), arr[:, 1].copy(), arr[:, 2].copy()


@lru_cache(maxsize=None)
def _moment_matrix(max_deg):
    """Static matrix M[n] = sum_m C[n,m] p^{-(|n|+|m|)/2} D^m J."""
    idx, pos, _ = _multi_index_table(max_deg)
    size = len(idx)
    coeff = np.zeros((size, size))
    for i, n in enumerate(idx):
        for kx in range(n[0] // 2 + 1):
            cx = math.comb(n[0], 2 * kx) * _double_factorial(2 * kx - 1)
            for ky in range(n[1] // 2 + 1):
                cy = math.comb(n[1], 2 * ky) * _double_factorial(2 * ky - 1)
                for kz in range(n[2] // 2 + 1):
                    cz = math.comb(n[2], 2 * kz) * _double_factorial(2 * kz - 1)
                    m = (n[0] - 2 * kx, n[1] - 2 * ky, n[2] - 2 * kz)
                    coeff[i, pos[m]] += cx * cy * cz
    return coeff


@lru_cache(maxsize=None)
def _degree_vector(max_deg):
    idx, _, _ = _multi_index_table(max_deg)
    return np.asarray(
        [m[0] + m[1] + m[2] for m in idx], dtype=np.float64
    )


def _cart_deriv_table(js, qvec, max_deg):
    """Cartesian derivatives D^m J for all |m| <= max_deg, flat in table order."""
    idx, _, _ = _multi_index_table(max_deg)
    return jnp.stack([_dmoment(js, m, qvec) for m in idx])


def _moment_cube(js, p, qvec, max_deg):
    """Moments M[n] = int q^n J(|q|), |n| <= max_deg, on a (max_deg+1)^3 cube."""
    idx, _, _ = _multi_index_table(max_deg)
    deg = _degree_vector(max_deg)
    scale = (2.0 * p) ** (-0.5 * deg)
    dv = _cart_deriv_table(js, qvec, max_deg)
    vals = scale * (_moment_matrix(max_deg) @ (scale * dv))
    ix, iy, iz = _multi_index_arrays(max_deg)
    size = max_deg + 1
    return (
        jnp.zeros((size, size, size), dtype=jnp.float64)
        .at[ix, iy, iz]
        .set(vals)
    )


@lru_cache(maxsize=None)
def _batch_funcs(kind, max_deg, shape):
    func = radial_j_field if kind == "field" else radial_j_sq
    funcs = [func]
    if max_deg >= 1:
        funcs.append(jax.grad(func, argnums=1))
    for _ in range(2, max_deg + 1):
        funcs.append(jax.jacfwd(funcs[-1], argnums=1))
    return tuple(jax.jit(jax.vmap(g)) for g in funcs)


def batch_derivs(p_arr, q_arr, lam_arr, n_arr, kind, max_deg):
    funcs = _batch_funcs(kind, max_deg, tuple(p_arr.shape))
    return tuple(f(p_arr, q_arr, lam_arr, n_arr) for f in funcs)


def _moment(derivs, powers, p):
    # Full Cartesian moment of s^n against the kernel.  The recursion
    # I(n+e_i) = (d_i I(n) + n_i I(n-e_i)) / (2p) gives the Hermite sum over
    # derivatives of the master integral J.
    nx, ny, nz = powers
    total_deg = nx + ny + nz
    out = jnp.zeros((), dtype=jnp.float64)
    for kx in range(nx // 2 + 1):
        cx = math.comb(nx, 2 * kx) * _double_factorial(2 * kx - 1)
        for ky in range(ny // 2 + 1):
            cy = math.comb(ny, 2 * ky) * _double_factorial(2 * ky - 1)
            for kz in range(nz // 2 + 1):
                cz = math.comb(nz, 2 * kz) * _double_factorial(2 * kz - 1)
                mx = nx - 2 * kx
                my = ny - 2 * ky
                mz = nz - 2 * kz
                deg = mx + my + mz
                idx = (0,) * mx + (1,) * my + (2,) * mz
                if deg == 0:
                    val = derivs[0]
                else:
                    if deg >= len(derivs) or derivs[deg] is None:
                        raise ValueError("moment order not implemented")
                    val = derivs[deg][idx]
                out = out + cx * cy * cz * val / (2.0 * p) ** (total_deg - kx - ky - kz)
    return out


def primitive_field(pvec, qvec, p, derivs, comp_a, comp_b, a, b):
    cx = poly_coeffs(comp_a[0], comp_b[0], pvec[0], a[0], b[0])
    cy = poly_coeffs(comp_a[1], comp_b[1], pvec[1], a[1], b[1])
    cz = poly_coeffs(comp_a[2], comp_b[2], pvec[2], a[2], b[2])
    out = jnp.zeros(3, dtype=jnp.float64)
    for nx in range(len(cx)):
        for ny in range(len(cy)):
            for nz in range(len(cz)):
                coeff = cx[nx] * cy[ny] * cz[nz]
                base = _moment(derivs, (nx, ny, nz), p)
                for axis in range(3):
                    shifted = [nx, ny, nz]
                    shifted[axis] += 1
                    out = out.at[axis].add(
                        coeff * (_moment(derivs, tuple(shifted), p) + qvec[axis] * base)
                    )
    return out


def primitive_sq(pvec, p, derivs, comp_a, comp_b, a, b):
    cx = poly_coeffs(comp_a[0], comp_b[0], pvec[0], a[0], b[0])
    cy = poly_coeffs(comp_a[1], comp_b[1], pvec[1], a[1], b[1])
    cz = poly_coeffs(comp_a[2], comp_b[2], pvec[2], a[2], b[2])
    out = jnp.zeros((), dtype=jnp.float64)
    for nx in range(len(cx)):
        for ny in range(len(cy)):
            for nz in range(len(cz)):
                coeff = cx[nx] * cy[ny] * cz[nz]
                out = out + coeff * _moment(derivs, (nx, ny, nz), p)
    return out


def ao_matrices_legacy(geometry, basis, cpp_center, alpha, lam, n, core_cutoff=None):
    """Return u (3, nao, nao) and u2 (nao, nao) in the normalized AO basis."""
    nao = len(basis.aos)
    center = geometry[cpp_center]
    keys = []
    key_index = {}
    p_list = []
    q_list = []
    pvec_list = []
    kfac_list = []
    geom_list = []
    for sa, sh_a in enumerate(basis.shells):
        a = geometry[sh_a.atom]
        for sb, sh_b in enumerate(basis.shells):
            b = geometry[sh_b.atom]
            for ia, ea in enumerate(sh_a.exps):
                for ib, eb in enumerate(sh_b.exps):
                    key = (sa, sb, ia, ib)
                    if key in key_index:
                        continue
                    p = ea + eb
                    pvec = (ea * a + eb * b) / p
                    qvec = pvec - center
                    kfac = jnp.exp(-ea * eb * jnp.dot(a - b, a - b) / p)
                    key_index[key] = len(keys)
                    keys.append(key)
                    p_list.append(p)
                    q_list.append(qvec)
                    pvec_list.append(pvec)
                    kfac_list.append(kfac)
                    geom_list.append((a, b))
    p_arr = jnp.asarray(p_list)
    q_arr = jnp.stack(q_list)
    s_arr = jnp.einsum("ij,ij->i", q_arr, q_arr)
    lam_arr = jnp.full_like(p_arr, lam)
    n_arr = jnp.full_like(p_arr, float(n))

    groups = {}
    for k, key in enumerate(keys):
        sa, sb, ia, ib = key
        lsum = basis.shells[sa].l + basis.shells[sb].l
        groups.setdefault(lsum, []).append(k)

    cache = {}
    for lsum, idxs in groups.items():
        sel = jnp.asarray(idxs)
        d_field = batch_sderivs(
            p_arr[sel], s_arr[sel], lam_arr[sel], n_arr[sel], "field", lsum + 1
        )
        d_sq = batch_sderivs(
            p_arr[sel], s_arr[sel], lam_arr[sel], n_arr[sel], "sq", lsum
        )
        for local, k in enumerate(idxs):
            cache[keys[k]] = {
                "p": p_arr[k],
                "pvec": pvec_list[k],
                "qvec": q_list[k],
                "kfac": kfac_list[k],
                "field": tuple(d_field[i][local] for i in range(len(d_field))),
                "sq": tuple(d_sq[i][local] for i in range(len(d_sq))),
            }

    u = jnp.zeros((3, nao, nao), dtype=jnp.float64)
    u2 = jnp.zeros((nao, nao), dtype=jnp.float64)
    for mu, (sa, ica, comp_a, idx_a) in enumerate(basis.aos):
        sh_a = basis.shells[sa]
        a = geometry[sh_a.atom]
        na = basis.norms[sa][ica]
        for nu, (sb, icb, comp_b, idx_b) in enumerate(basis.aos):
            sh_b = basis.shells[sb]
            b = geometry[sh_b.atom]
            nb = basis.norms[sb][icb]
            for ia, ea in enumerate(sh_a.exps):
                ca = sh_a.coeffs[ica, ia]
                for ib, eb in enumerate(sh_b.exps):
                    cb = sh_b.coeffs[icb, ib]
                    key = (sa, sb, ia, ib)
                    entry = cache[key]
                    pref = na * nb * ca * cb * entry["kfac"]
                    u = u.at[:, idx_a, idx_b].add(
                        pref * _primitive_field_s(entry["pvec"], entry["qvec"], entry["p"], entry["field"], comp_a, comp_b, a, b)
                    )
                    u2 = u2.at[idx_a, idx_b].add(
                        pref * _primitive_sq_s(entry["pvec"], entry["qvec"], entry["p"], entry["sq"], comp_a, comp_b, a, b)
                    )
    return u, u2


def _ao_matrices_impl(geometry, basis, cpp_center, alpha, lam, n,
                      sderivs_fn=None):
    """Implementation of :func:`ao_matrices` (see wrapper below)."""
    if sderivs_fn is None:
        sderivs_fn = batch_sderivs
    nao = len(basis.aos)
    center = geometry[cpp_center]

    shell_aos = {}
    for mu, (sa, ica, comp, idx_a) in enumerate(basis.aos):
        shell_aos.setdefault(sa, []).append((mu, ica, comp, idx_a))

    # Primitive-pair cache, built once for all shell pairs.  Grouping by
    # lsum keeps the number of distinct jitted derivative shapes small.
    cache = {}
    p_lists = {}
    pair_keys = []
    p_list = []
    q_list = []
    pvec_list = []
    kfac_list = []
    key_index = {}
    for sa, sh_a in enumerate(basis.shells):
        a0 = geometry[sh_a.atom]
        for sb, sh_b in enumerate(basis.shells):
            b0 = geometry[sh_b.atom]
            idxs = []
            for ia, ea in enumerate(sh_a.exps):
                for ib, eb in enumerate(sh_b.exps):
                    key = (sa, sb, ia, ib)
                    idxs.append(key)
                    if key in key_index:
                        continue
                    p = ea + eb
                    pvec = (ea * a0 + eb * b0) / p
                    qvec = pvec - center
                    kfac = jnp.exp(
                        -ea * eb * jnp.dot(a0 - b0, a0 - b0) / p
                    )
                    key_index[key] = len(pair_keys)
                    pair_keys.append(key)
                    p_list.append(p)
                    q_list.append(qvec)
                    pvec_list.append(pvec)
                    kfac_list.append(kfac)
                    cache[key] = {
                        "p": p,
                        "pvec": pvec,
                        "qvec": qvec,
                        "kfac": kfac,
                    }
            p_lists[(sa, sb)] = idxs

    p_all = jnp.asarray(p_list)
    q_all = jnp.stack(q_list)
    s_all = jnp.einsum("ij,ij->i", q_all, q_all)
    lam_all = jnp.full_like(p_all, lam)
    n_all = jnp.full_like(p_all, n)
    groups = {}
    for k, key in enumerate(pair_keys):
        lsum = basis.shells[key[0]].l + basis.shells[key[1]].l
        groups.setdefault(lsum, []).append(k)
    for lsum, idxs in groups.items():
        sel = jnp.asarray(idxs)
        d_field = sderivs_fn(
            p_all[sel], s_all[sel], lam_all[sel], n_all[sel],
            "field", lsum + 1,
        )
        d_sq = sderivs_fn(
            p_all[sel], s_all[sel], lam_all[sel], n_all[sel],
            "sq", lsum,
        )
        for local, k in enumerate(idxs):
            cache[pair_keys[k]]["field"] = tuple(
                d[local] for d in d_field
            )
            cache[pair_keys[k]]["sq"] = tuple(d[local] for d in d_sq)

    u = jnp.zeros((3, nao, nao), dtype=jnp.float64)
    u2 = jnp.zeros((nao, nao), dtype=jnp.float64)

    for sa, sh_a in enumerate(basis.shells):
        a = geometry[sh_a.atom]
        list_a = shell_aos[sa]
        for sb, sh_b in enumerate(basis.shells):
            b = geometry[sh_b.atom]
            lsum = sh_a.l + sh_b.l
            ns = lsum + 1
            list_b = shell_aos[sb]

            pairs = []
            for mu, ica, comp_a, idx_a in list_a:
                for nu, icb, comp_b, idx_b in list_b:
                    pairs.append(
                        (mu, nu, ica, icb, comp_a, comp_b, idx_a, idx_b)
                    )
            idx_a_arr = jnp.asarray([p[6] for p in pairs], dtype=jnp.int32)
            idx_b_arr = jnp.asarray([p[7] for p in pairs], dtype=jnp.int32)
            na_arr = jnp.asarray([basis.norms[sa][p[2]] for p in pairs])
            nb_arr = jnp.asarray([basis.norms[sb][p[3]] for p in pairs])

            for key in p_lists[(sa, sb)]:
                ia, ib = key[2], key[3]
                entry = cache[key]
                p = entry["p"]
                pvec = entry["pvec"]
                qvec = entry["qvec"]
                kfac = entry["kfac"]
                fjs = entry["field"]
                sjs = entry["sq"]
                m_field = _moment_cube(fjs, p, qvec, lsum + 1)
                m_sq = _moment_cube(sjs, p, qvec, lsum)

                cx_rows = []
                cy_rows = []
                cz_rows = []
                for _, _, ica, icb, comp_a, comp_b, _, _ in pairs:
                    cx_rows.append(jnp.pad(
                        poly_coeffs(
                            comp_a[0], comp_b[0], pvec[0], a[0], b[0]
                        ), (0, ns - (comp_a[0] + comp_b[0] + 1))
                    ))
                    cy_rows.append(jnp.pad(
                        poly_coeffs(
                            comp_a[1], comp_b[1], pvec[1], a[1], b[1]
                        ), (0, ns - (comp_a[1] + comp_b[1] + 1))
                    ))
                    cz_rows.append(jnp.pad(
                        poly_coeffs(
                            comp_a[2], comp_b[2], pvec[2], a[2], b[2]
                        ), (0, ns - (comp_a[2] + comp_b[2] + 1))
                    ))
                cx = jnp.stack(cx_rows)
                cy = jnp.stack(cy_rows)
                cz = jnp.stack(cz_rows)

                base = jnp.einsum(
                    "pi,pj,pk,ijk->p", cx, cy, cz,
                    m_field[:ns, :ns, :ns],
                )
                sx = jnp.einsum(
                    "pi,pj,pk,ijk->p", cx, cy, cz,
                    m_field[1:ns + 1, :ns, :ns],
                )
                sy = jnp.einsum(
                    "pi,pj,pk,ijk->p", cx, cy, cz,
                    m_field[:ns, 1:ns + 1, :ns],
                )
                sz = jnp.einsum(
                    "pi,pj,pk,ijk->p", cx, cy, cz,
                    m_field[:ns, :ns, 1:ns + 1],
                )
                sqv = jnp.einsum("pi,pj,pk,ijk->p", cx, cy, cz, m_sq)

                ca = jnp.asarray([sh_a.coeffs[p[2], ia] for p in pairs])
                cb = jnp.asarray([sh_b.coeffs[p[3], ib] for p in pairs])
                pref = na_arr * nb_arr * ca * cb * kfac
                fvals = jnp.stack(
                    [
                        sx + qvec[0] * base,
                        sy + qvec[1] * base,
                        sz + qvec[2] * base,
                    ],
                    axis=1,
                )
                u = u.at[:, idx_a_arr, idx_b_arr].add(
                    (pref[:, None] * fvals).T
                )
                u2 = u2.at[idx_a_arr, idx_b_arr].add(pref * sqv)
    return u, u2


@lru_cache(maxsize=None)
def _moment_k_table(max_deg):
    """Static Hermite table for the batched moment construction.

    Each entry is ``(px, py, pz, coef, l_index)``: the powers of Q for every
    multi-index, the product of the binomial/double-factorial coefficients
    times 2**(|m|-K), and the index of the scalar s-derivative to contract.
    Invalid combinations (2 k_i > m_i) are stored with zero coefficient.
    Grouping all multi-indices of one order into static arrays removes the
    per-primitive-pair Python loops from the traced graph.
    """
    idx, _, _ = _multi_index_table(max_deg)
    mx = np.asarray([m[0] for m in idx], dtype=np.int64)
    my = np.asarray([m[1] for m in idx], dtype=np.int64)
    mz = np.asarray([m[2] for m in idx], dtype=np.int64)
    deg = mx + my + mz
    entries = []
    kmax = max_deg // 2
    for kx in range(kmax + 1):
        for ky in range(kmax + 1):
            for kz in range(kmax + 1):
                valid = (2 * kx <= mx) & (2 * ky <= my) & (2 * kz <= mz)
                if not valid.any():
                    continue
                order = deg - (kx + ky + kz)
                px = np.where(valid, mx - 2 * kx, 0).astype(np.int64)
                py = np.where(valid, my - 2 * ky, 0).astype(np.int64)
                pz = np.where(valid, mz - 2 * kz, 0).astype(np.int64)
                coef = np.zeros(len(idx), dtype=np.float64)
                for position in np.flatnonzero(valid):
                    coef[position] = (
                        math.comb(int(mx[position]), 2 * kx)
                        * _double_factorial(2 * kx - 1)
                        * math.comb(int(my[position]), 2 * ky)
                        * _double_factorial(2 * ky - 1)
                        * math.comb(int(mz[position]), 2 * kz)
                        * _double_factorial(2 * kz - 1)
                        * 2.0 ** int(order[position])
                    )
                l_index = np.where(valid, order, 0).astype(np.int64)
                entries.append((px, py, pz, coef, l_index))
    return tuple(entries)


def _moment_cubes_batch(js, p_arr, q_arr, max_deg, scale=None):
    """Moment cubes for a batch of primitive pairs, |n| <= max_deg.

    ``js`` is a tuple of arrays of shape (n,) with the scalar s-derivatives
    of J; ``p_arr`` is (n,) and ``q_arr`` is (n, 3).  ``scale`` is the
    static ``(2p)^(-|n|/2)`` table (n, n_index); it depends only on the
    exponents, so the caller passes it as a constant.  The return value has
    shape (n, max_deg+1, max_deg+1, max_deg+1) and matches ``_moment_cube``
    applied pair by pair.
    """
    n = p_arr.shape[0]
    js_stack = jnp.stack(tuple(js), axis=1)
    dv = jnp.zeros((n, len(_multi_index_table(max_deg)[0])), dtype=jnp.float64)
    powers = jnp.arange(max_deg + 1)
    qx_pow = q_arr[:, 0:1] ** powers[None, :]
    qy_pow = q_arr[:, 1:2] ** powers[None, :]
    qz_pow = q_arr[:, 2:3] ** powers[None, :]
    for px, py, pz, coef, l_index in _moment_k_table(max_deg):
        qfac = (
            jnp.take(qx_pow, px, axis=1, mode="clip")
            * jnp.take(qy_pow, py, axis=1, mode="clip")
            * jnp.take(qz_pow, pz, axis=1, mode="clip")
        )
        dv = dv + (
            jnp.asarray(coef)[None, :]
            * jnp.take(js_stack, l_index, axis=1, mode="clip")
        ) * qfac
    if scale is None:
        deg = _degree_vector(max_deg)
        scale = jnp.asarray(
            (2.0 * np.asarray(p_arr))[:, None] ** (-0.5 * deg)[None, :]
        )
    vals = scale * jnp.einsum(
        "nm,bm->bn", _moment_matrix(max_deg), scale * dv,
    )
    ix, iy, iz = _multi_index_arrays(max_deg)
    size = max_deg + 1
    return (
        jnp.zeros((n, size, size, size), dtype=jnp.float64)
        .at[:, ix, iy, iz]
        .set(vals)
    )


def _poly_coeffs_batch(l1_arr, l2_arr, pcoord, acoord, bcoord):
    """Batched Cartesian polynomial coefficients.

    ``l1_arr`` and ``l2_arr`` are integer arrays of shape (npairs,) with the
    per-axis exponents of the two AO components; ``pcoord`` is (nprim,) and
    ``acoord``/``bcoord`` are scalars.  The result has shape
    (nprim, npairs, max(l1)+max(l2)+1) and matches ``poly_coeffs`` padded to
    the common length.
    """
    npairs = l1_arr.shape[0]
    ns = int(l1_arr.max() + l2_arr.max()) + 1
    terms = []
    columns = []
    for i in range(int(l1_arr.max()) + 1):
        for j in range(int(l2_arr.max()) + 1):
            valid = (l1_arr >= i) & (l2_arr >= j)
            if not valid.any():
                continue
            coef = np.asarray(
                [
                    math.comb(int(v1), i) * math.comb(int(v2), j)
                    if (v1 >= i and v2 >= j) else 0.0
                    for v1, v2 in zip(l1_arr, l2_arr)
                ],
                dtype=np.float64,
            )
            e1 = np.where(valid, l1_arr - i, 0).astype(np.int64)
            e2 = np.where(valid, l2_arr - j, 0).astype(np.int64)
            terms.append(
                coef[None, :]
                * (pcoord[:, None] - acoord) ** e1[None, :]
                * (pcoord[:, None] - bcoord) ** e2[None, :]
            )
            columns.append(i + j)
    if not terms:
        return jnp.zeros((pcoord.shape[0], npairs, ns), dtype=jnp.float64)
    stacked = jnp.stack(terms, axis=2)
    selector = np.zeros((len(terms), ns), dtype=np.float64)
    for position, column in enumerate(columns):
        selector[position, column] = 1.0
    return jnp.einsum("bpt,tn->bpn", stacked, jnp.asarray(selector))


def _ao_matrices_batch_impl(geometry, basis, cpp_center, alpha, lam, n,
                            sderivs_fn=None):
    """Vectorised AO-matrix assembly over primitive pairs and AO pairs.

    The per-primitive-pair Python loops of ``_ao_matrices_impl`` are replaced
    by one batched moment-cube construction per angular-momentum group and
    one batched polynomial table per shell pair.  The values match the
    reference implementation; the traced graph is much smaller.
    """
    if sderivs_fn is None:
        sderivs_fn = batch_sderivs
    nao = len(basis.aos)
    center = geometry[cpp_center]

    shell_aos = {}
    for mu, (sa, ica, comp, idx_a) in enumerate(basis.aos):
        shell_aos.setdefault(sa, []).append((mu, ica, comp, idx_a))

    keys = []
    key_index = {}
    p_list = []
    q_list = []
    pvec_list = []
    kfac_list = []
    pair_lists = {}
    for sa, sh_a in enumerate(basis.shells):
        a0 = geometry[sh_a.atom]
        for sb, sh_b in enumerate(basis.shells):
            b0 = geometry[sh_b.atom]
            idxs = []
            for ia, ea in enumerate(sh_a.exps):
                for ib, eb in enumerate(sh_b.exps):
                    key = (sa, sb, ia, ib)
                    idxs.append(key)
                    if key in key_index:
                        continue
                    p = ea + eb
                    pvec = (ea * a0 + eb * b0) / p
                    qvec = pvec - center
                    kfac = jnp.exp(-ea * eb * jnp.dot(a0 - b0, a0 - b0) / p)
                    key_index[key] = len(keys)
                    keys.append(key)
                    p_list.append(p)
                    q_list.append(qvec)
                    pvec_list.append(pvec)
                    kfac_list.append(kfac)
            pair_lists[(sa, sb)] = idxs

    p_all = jnp.asarray(p_list)
    q_all = jnp.stack(q_list)
    s_all = jnp.einsum("ij,ij->i", q_all, q_all)
    lam_all = jnp.full_like(p_all, lam)
    n_all = jnp.full_like(p_all, n)

    groups = {}
    for k, key in enumerate(keys):
        lsum = basis.shells[key[0]].l + basis.shells[key[1]].l
        groups.setdefault(lsum, []).append(k)
    cube_field = {}
    cube_sq = {}
    position = {}
    for lsum, idxs in groups.items():
        sel = jnp.asarray(idxs)
        d_field = sderivs_fn(
            p_all[sel], s_all[sel], lam_all[sel], n_all[sel],
            "field", lsum + 1,
        )
        d_sq = sderivs_fn(
            p_all[sel], s_all[sel], lam_all[sel], n_all[sel],
            "sq", lsum,
        )
        p_group = np.asarray([p_list[k] for k in idxs])
        cube_field[lsum] = _moment_cubes_batch(
            d_field, p_all[sel], q_all[sel], lsum + 1,
            scale=jnp.asarray(
                (2.0 * p_group)[:, None]
                ** (-0.5 * _degree_vector(lsum + 1))[None, :]
            ),
        )
        cube_sq[lsum] = _moment_cubes_batch(
            d_sq, p_all[sel], q_all[sel], lsum,
            scale=jnp.asarray(
                (2.0 * p_group)[:, None]
                ** (-0.5 * _degree_vector(lsum))[None, :]
            ),
        )
        for local, k in enumerate(idxs):
            position[k] = (lsum, local)

    u = jnp.zeros((3, nao, nao), dtype=jnp.float64)
    u2 = jnp.zeros((nao, nao), dtype=jnp.float64)

    for sa, sh_a in enumerate(basis.shells):
        a = geometry[sh_a.atom]
        la = sh_a.l
        list_a = shell_aos[sa]
        for sb, sh_b in enumerate(basis.shells):
            b = geometry[sh_b.atom]
            lb = sh_b.l
            lsum = la + lb
            ns = lsum + 1
            list_b = shell_aos[sb]

            pairs = []
            for mu, ica, comp_a, idx_a in list_a:
                for nu, icb, comp_b, idx_b in list_b:
                    pairs.append(
                        (mu, nu, ica, icb, comp_a, comp_b, idx_a, idx_b)
                    )
            idx_a_arr = jnp.asarray([p[6] for p in pairs], dtype=jnp.int32)
            idx_b_arr = jnp.asarray([p[7] for p in pairs], dtype=jnp.int32)
            na_arr = jnp.asarray([basis.norms[sa][p[2]] for p in pairs])
            nb_arr = jnp.asarray([basis.norms[sb][p[3]] for p in pairs])

            idxs = pair_lists[(sa, sb)]
            _, locals_arr = zip(*[position[key_index[key]] for key in idxs])
            locals_arr = jnp.asarray(locals_arr, dtype=jnp.int32)
            m_field = cube_field[lsum][locals_arr]
            m_sq = cube_sq[lsum][locals_arr]
            pvec = jnp.stack([pvec_list[key_index[key]] for key in idxs])
            qvec = jnp.stack([q_list[key_index[key]] for key in idxs])
            kfac = jnp.stack([kfac_list[key_index[key]] for key in idxs])

            ca_bp = np.asarray(
                [
                    [sh_a.coeffs[pair[2], key[2]] for pair in pairs]
                    for key in idxs
                ],
                dtype=np.float64,
            )
            cb_bp = np.asarray(
                [
                    [sh_b.coeffs[pair[3], key[3]] for pair in pairs]
                    for key in idxs
                ],
                dtype=np.float64,
            )
            pref = (
                na_arr[None, :] * nb_arr[None, :]
                * jnp.asarray(ca_bp) * jnp.asarray(cb_bp)
                * kfac[:, None]
            )

            l1x = np.asarray([p[4][0] for p in pairs], dtype=np.int64)
            l2x = np.asarray([p[5][0] for p in pairs], dtype=np.int64)
            l1y = np.asarray([p[4][1] for p in pairs], dtype=np.int64)
            l2y = np.asarray([p[5][1] for p in pairs], dtype=np.int64)
            l1z = np.asarray([p[4][2] for p in pairs], dtype=np.int64)
            l2z = np.asarray([p[5][2] for p in pairs], dtype=np.int64)
            cx = _poly_coeffs_batch(l1x, l2x, pvec[:, 0], a[0], b[0])
            cy = _poly_coeffs_batch(l1y, l2y, pvec[:, 1], a[1], b[1])
            cz = _poly_coeffs_batch(l1z, l2z, pvec[:, 2], a[2], b[2])
            coef3 = (
                cx[:, :, :, None, None]
                * cy[:, :, None, :, None]
                * cz[:, :, None, None, :]
            )

            base = jnp.einsum(
                "bpijk,bijk->bp", coef3, m_field[:, :ns, :ns, :ns],
            )
            sx = jnp.einsum(
                "bpijk,bijk->bp", coef3, m_field[:, 1:ns + 1, :ns, :ns],
            )
            sy = jnp.einsum(
                "bpijk,bijk->bp", coef3, m_field[:, :ns, 1:ns + 1, :ns],
            )
            sz = jnp.einsum(
                "bpijk,bijk->bp", coef3, m_field[:, :ns, :ns, 1:ns + 1],
            )
            sqv = jnp.einsum("bpijk,bijk->bp", coef3, m_sq)

            fvals = jnp.stack(
                [
                    sx + qvec[:, 0:1] * base,
                    sy + qvec[:, 1:2] * base,
                    sz + qvec[:, 2:3] * base,
                ],
                axis=2,
            )
            u = u.at[:, idx_a_arr, idx_b_arr].add(
                jnp.einsum("bp,bpx->px", pref, fvals).T
            )
            u2 = u2.at[idx_a_arr, idx_b_arr].add(
                jnp.einsum("bp,bp->p", pref, sqv)
            )
    return u, u2


def _ao_matrices_batch(geometry, basis, cpp_center, alpha, lam, n):
    """Eager vectorised AO matrices (reference values for testing)."""
    with jax.disable_jit():
        return _ao_matrices_batch_impl(
            geometry, basis, cpp_center, alpha, lam, n,
        )


_AO_JIT_CACHE = {}


def _basis_key(basis, cpp_center):
    """Structural key so geometry scans reuse one compiled kernel."""
    shells = tuple(
        (
            int(sh.atom),
            int(sh.l),
            sh.exps.tobytes(),
            sh.coeffs.tobytes(),
            sh.coeffs.shape,
        )
        for sh in basis.shells
    )
    norms = tuple(
        tuple(float(v) for v in row) for row in basis.norms
    )
    return (int(cpp_center), bool(getattr(basis, "spherical", False)), shells, norms)


def ao_matrices_jit(geometry, basis, cpp_center, alpha, lam, n,
                    core_cutoff=None):
    """Jitted AO-matrix path (opt-in; kept for performance benchmarks).

    The Python loops run once at trace time.  The compiled function is
    cached by the basis structure, so repeated SCF cycles and bond-length
    scans (which rebuild the Basis object but keep the same shells) do not
    re-trace or recompile.
    """
    key = _basis_key(basis, cpp_center)
    item = _AO_JIT_CACHE.get(key)
    if item is None:
        def run(geom, a, l, nn):
            return _ao_matrices_impl(geom, basis, cpp_center, a, l, nn)

        item = (basis, jax.jit(run))
        _AO_JIT_CACHE[key] = item
    return item[1](geometry, alpha, lam, n)


def ao_matrices(geometry, basis, cpp_center, alpha, lam, n, core_cutoff=None):
    """Return u (3, nao, nao) and u2 (nao, nao) in the normalized AO basis.

    The default path is eager (no XLA compilation).  It is the safe
    reference implementation: the jitted path can select a different SCF
    branch at multi-solution geometries such as CaH 6s4p2d at 3.80 bohr.
    Use :func:`ao_matrices_jit` only for performance work, and validate the
    target geometry against this eager path first.
    """
    with jax.disable_jit():
        return _ao_matrices_impl(geometry, basis, cpp_center, alpha, lam, n)


def _ao_matrices_geom(geometry, basis, cpp_center, alpha, lam, n):
    """Eager AO matrices whose reverse-mode rule is the analytic kernel VJP."""
    with jax.disable_jit():
        return _ao_matrices_batch_impl(
            geometry, basis, cpp_center, alpha, lam, n,
            sderivs_fn=_batch_sderivs_geom,
        )


def core_field(geometry, cpp_center, core_indices, charges, delta_c=None, n_c=None):
    field = jnp.zeros(3, dtype=jnp.float64)
    center = geometry[cpp_center]
    for idx, q in zip(core_indices, charges):
        if idx == cpp_center:
            continue
        dvec = geometry[idx] - center
        r = jnp.sqrt(jnp.dot(dvec, dvec) + 1.0e-24)
        if delta_c is None:
            fcut = 1.0
        else:
            fcut = (1.0 - jnp.exp(-delta_c * r * r)) ** n_c
        field = field + q * dvec / r**3 * fcut
    return field


def cpp_terms(geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
              core_indices, charges, delta_c=None, n_c=None, kernel="eager",
              core_dm=None):
    if getattr(basis, "spherical", False):
        c2s = jnp.asarray(basis.cart2sph)
        dm_alpha = c2s @ dm_alpha @ c2s.T
        dm_beta = c2s @ dm_beta @ c2s.T
    if kernel == "eager":
        u, u2 = ao_matrices(geometry, basis, cpp_center, alpha, lam, n)
    elif kernel == "geom":
        u, u2 = _ao_matrices_geom(geometry, basis, cpp_center, alpha, lam, n)
    else:
        raise ValueError("kernel must be 'eager' or 'geom', got %r" % (kernel,))
    if core_dm is not None:
        # Frozen density of the explicitly represented core orbitals,
        # supplied in the same (Cartesian) AO basis as u.  The core is
        # closed shell, so half of it is removed from each spin block.
        core_dm = jnp.asarray(core_dm)
        dm_alpha = dm_alpha - 0.5 * core_dm
        dm_beta = dm_beta - 0.5 * core_dm
    total_dm = dm_alpha + dm_beta
    fcore = core_field(geometry, cpp_center, core_indices, charges, delta_c, n_c)
    tr_u = jnp.einsum("mn,xnm->x", total_dm, u)
    tr_u2 = jnp.einsum("mn,nm->", total_dm, u2)
    ex_a = jnp.zeros((), dtype=jnp.float64)
    ex_b = jnp.zeros((), dtype=jnp.float64)
    for x in range(3):
        ex_a = ex_a + jnp.trace(dm_alpha @ u[x] @ dm_alpha @ u[x])
        ex_b = ex_b + jnp.trace(dm_beta @ u[x] @ dm_beta @ u[x])
    field = fcore - tr_u
    energy = -0.5 * alpha * (jnp.dot(field, field) + tr_u2 - ex_a - ex_b)
    return {
        "energy": energy,
        "field": field,
        "fcore": fcore,
        "tr_u": tr_u,
        "tr_u2": tr_u2,
        "ex_alpha": ex_a,
        "ex_beta": ex_b,
    }


def cpp_energy(geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
               core_indices, charges, delta_c=None, n_c=None, kernel="eager",
               core_dm=None):
    return cpp_terms(
        geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
        core_indices, charges, delta_c, n_c, kernel=kernel, core_dm=core_dm,
    )["energy"]


def max_angular_momentum(basis):
    """Largest shell angular momentum in a ``Basis``."""
    return max((shell.l for shell in basis.shells), default=0)


def cpp_energy_param_grad(geometry, dm_alpha, dm_beta, basis, cpp_center,
                          alpha, lam, n, core_indices, charges,
                          delta_c=None, n_c=None, core_dm=None):
    """Fixed-density parameter derivatives of the CPP energy.

    Returns ``(dE/dalpha, dE/dlam, dE/drho)`` with ``rho = 1/sqrt(lam)``.
    The alpha derivative is analytic: the energy is linear in alpha, so
    ``dE/dalpha = E/alpha``.  The lambda derivative is obtained by
    differentiating the same energy with JAX; the rho derivative follows
    from ``dlam/drho = -2/rho**3``.
    """
    e0 = cpp_energy(
        geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
        core_indices, charges, delta_c, n_c, core_dm=core_dm,
    )
    dalpha = float(e0) / float(alpha)

    def e_lam(l):
        return cpp_energy(
            geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, l, n,
            core_indices, charges, delta_c, n_c, core_dm=core_dm,
        )

    dlam = float(jax.grad(e_lam)(jnp.asarray(lam)))
    rho = 1.0 / np.sqrt(float(lam))
    drho = dlam * (-2.0 / rho ** 3)
    return dalpha, dlam, drho


def resolve_gradient_mode(basis, mode="auto", kernel="eager"):
    """Resolve a gradient mode request against the basis angular momentum.

    Reverse-mode differentiation of the moment-table kernel grows steeply
    with the angular momentum.  On CaH 1f (nao 45) the first reverse-mode
    compile did not finish in 30 min and reached about 125 GB RSS, whereas
    forward mode completed the same case in 1505 s including compilation.
    ``auto`` therefore selects forward mode whenever any shell has l >= 3
    and reverse mode otherwise.  An explicit ``reverse`` request on such a
    basis is refused.

    With ``kernel='geom'`` the reverse rule is the analytic kernel VJP, so
    the angular-momentum restriction does not apply and reverse mode is
    always selected.
    """
    if mode not in ("auto", "reverse", "forward"):
        raise ValueError(
            "mode must be 'auto', 'reverse' or 'forward', got %r" % (mode,)
        )
    if kernel not in ("eager", "geom"):
        raise ValueError("kernel must be 'eager' or 'geom', got %r" % (kernel,))
    if kernel == "geom":
        if mode == "forward":
            raise ValueError(
                "kernel='geom' defines a reverse-mode rule only; "
                "use mode='reverse' or mode='auto'."
            )
        return "reverse"
    lmax = max_angular_momentum(basis)
    if mode == "auto":
        return "forward" if lmax >= 3 else "reverse"
    if mode == "reverse" and lmax >= 3:
        raise ValueError(
            "reverse-mode CPP gradients are not supported for basis sets "
            "with l >= 3 (found l = %d): the first compile can exceed "
            "30 min and 100 GB of memory. Use mode='forward' or the "
            "default mode='auto'." % lmax
        )
    return mode


def cpp_gradient(geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
                 core_indices, charges, delta_c=None, n_c=None, *, mode="auto",
                 kernel="geom", cache=False, core_dm=None):
    """Geometry gradient of the CPP energy.

    ``kernel='geom'`` is the release default.  It replaces the reverse rule
    of the semi-analytic kernel by the analytic VJP
    (``_batch_sderivs_geom``): the backward pass never traverses the
    quadrature or the series, and reverse mode is used for every angular
    momentum.  The forward value is unchanged; the measured crossover on
    CaH is c = 2.3 (9 AO) and 4.4 (35 AO), or 0.38 and 0.78 with the
    program cache.  ``kernel='eager'`` retains the previous AD path for
    comparison.  ``cache=True`` (geom only) traces the gradient program
    once per basis and parameter set and executes the stored jaxpr on later
    calls.

    ``mode`` selects the differentiation path for ``kernel='eager'``.
    ``auto`` uses forward mode (``jax.jacfwd``) when the basis contains any
    shell with l >= 3 and reverse mode (``jax.grad``) otherwise.  Reverse
    mode through the moment-table kernel is memory-prohibitive for f and g
    shells: on CaH 1f the first compile exceeded 30 min and 125 GB RSS on
    Linux, while forward mode finished the same case in 1505 s including
    compilation and later calls are cheap.  An explicit ``reverse`` request
    on a basis with l >= 3 raises ``ValueError``.
    """
    resolved = resolve_gradient_mode(basis, mode, kernel)
    if cache:
        if kernel != "geom":
            raise ValueError("cache=True requires kernel='geom'")
        return cpp_gradient_cached(
            geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
            core_indices, charges, delta_c, n_c, core_dm=core_dm,
        )
    fun = lambda g: cpp_energy(
        g, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
        core_indices, charges, delta_c, n_c, kernel=kernel,
        core_dm=core_dm,
    )
    if resolved == "forward":
        return jax.jacfwd(fun)(geometry)
    return jax.grad(fun)(geometry)


_GRAD_PROGRAM_CACHE = {}


def _grad_program_key(basis, cpp_center, alpha, lam, n, core_indices, charges,
                      delta_c, n_c):
    return (
        _basis_key(basis, cpp_center),
        float(alpha), float(lam), float(n),
        tuple(int(index) for index in core_indices),
        tuple(float(charge) for charge in charges),
        None if delta_c is None else float(delta_c),
        None if n_c is None else int(n_c),
        int(QUAD_T.shape[0]), float(QUAD_T[-1]),
    )


def cpp_gradient_cached(geometry, dm_alpha, dm_beta, basis, cpp_center,
                        alpha, lam, n, core_indices, charges, delta_c=None,
                        n_c=None, core_dm=None):
    """Geometry gradient executed from a cached traced program.

    The gradient is traced once per basis and parameter set with the
    geometry and the two spin density matrices as dynamic arguments.
    Later calls execute the stored jaxpr with ``jax.core.eval_jaxpr``
    without re-tracing; the first call also pays the one-time JAX dispatch
    compilation of the program's primitives.  Values are identical to
    ``cpp_gradient(..., kernel='geom')``.
    """
    key = _grad_program_key(
        basis, cpp_center, alpha, lam, n, core_indices, charges, delta_c, n_c,
    )
    core = (np.zeros_like(np.asarray(dm_alpha)) if core_dm is None
            else np.asarray(core_dm))
    closed = _GRAD_PROGRAM_CACHE.get(key)
    if closed is None:
        def program(geom, dm_a, dm_b, dm_c):
            def energy(g):
                return cpp_energy(
                    g, dm_a, dm_b, basis, cpp_center, alpha, lam, n,
                    core_indices, charges, delta_c, n_c, kernel="geom",
                    core_dm=dm_c,
                )

            return jax.grad(energy)(geom)

        closed = jax.make_jaxpr(program)(geometry, dm_alpha, dm_beta, core)
        _GRAD_PROGRAM_CACHE[key] = closed
    result = jax.core.eval_jaxpr(
        closed.jaxpr, closed.consts, geometry, dm_alpha, dm_beta, core,
    )
    if isinstance(result, (list, tuple)):
        result = result[0]
    return result


def finite_difference(geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
                      core_indices, charges, step=1.0e-4, delta_c=None, n_c=None,
                      coords=None):
    grad = np.zeros_like(np.asarray(geometry))
    geo = np.asarray(geometry)
    if coords is None:
        coords = [(i, j) for i in range(geo.shape[0]) for j in range(3)]
    for i, j in coords:
        plus = geo.copy()
        minus = geo.copy()
        plus[i, j] += step
        minus[i, j] -= step
        ep = float(cpp_energy(jnp.asarray(plus), dm_alpha, dm_beta, basis, cpp_center,
                              alpha, lam, n, core_indices, charges, delta_c, n_c))
        em = float(cpp_energy(jnp.asarray(minus), dm_alpha, dm_beta, basis, cpp_center,
                              alpha, lam, n, core_indices, charges, delta_c, n_c))
        grad[i, j] = (ep - em) / (2.0 * step)
    return grad


def ao_overlap(basis):
    """AO overlap matrix from the primitive Gaussian formula."""
    nao = len(basis.aos)
    out = np.zeros((nao, nao))
    for mu, (sa, ica, comp_a, idx_a) in enumerate(basis.aos):
        sh_a = basis.shells[sa]
        a = basis.atoms[sh_a.atom]
        for nu, (sb, icb, comp_b, idx_b) in enumerate(basis.aos):
            sh_b = basis.shells[sb]
            b = basis.atoms[sh_b.atom]
            val = 0.0
            for ia, ea in enumerate(sh_a.exps):
                ca = sh_a.coeffs[ica, ia]
                for ib, eb in enumerate(sh_b.exps):
                    cb = sh_b.coeffs[icb, ib]
                    ov = 1.0
                    for axis in range(3):
                        ov *= _overlap_1d(
                            comp_a[axis], comp_b[axis], ea, eb, a[axis], b[axis]
                        )
                    val += ca * cb * ov
            out[idx_a, idx_b] = val * basis.norms[sa][ica] * basis.norms[sb][icb]
    return out


def set_quadrature(n, tmax):
    """Replace the radial quadrature grid (used by convergence tests)."""
    global QUAD_T, QUAD_W
    t, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (t + 1.0) * tmax
    w = 0.5 * w * tmax
    QUAD_T = jnp.asarray(t)
    QUAD_W = jnp.asarray(w)
