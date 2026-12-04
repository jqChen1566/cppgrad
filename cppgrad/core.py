import math

import jax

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
}

T_MAX = 40.0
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
    def __init__(self, atoms, shells, aos):
        self.atoms = np.asarray(atoms, dtype=np.float64)
        self.shells = shells
        self.aos = aos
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
    ao_loc = mol.ao_loc_nr()
    aos = []
    for s, sh in enumerate(shells):
        comps = CART_COMPONENTS[sh.l]
        start = ao_loc[s]
        for ic in range(sh.coeffs.shape[0]):
            for k, comp in enumerate(comps):
                aos.append((s, ic, comp, start + ic * len(comps) + k))
    if len(aos) != mol.nao:
        raise ValueError("AO mapping mismatch")
    return Basis(atoms, shells, aos)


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
    fcut = (1.0 - jnp.exp(-lam * u * u)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * jnp.sum(QUAD_W * fcut / (u * jnp.sqrt(p)) * ratio)


def radial_j_sq(p, qvec, lam, n):
    """J for f(u) = (1-exp(-lam u^2))^(2n) / u^4."""
    qn2 = jnp.dot(qvec, qvec) + 1.0e-24
    qn = jnp.sqrt(qn2)
    u = QUAD_T / jnp.sqrt(p)
    fcut = (1.0 - jnp.exp(-lam * u * u)) ** n
    ratio = _gaussian_ratio(p, qn, qn2, u)
    return 4.0 * jnp.pi * p ** (-0.5) * jnp.sum(QUAD_W * fcut * fcut / (u * u) * ratio)


def batch_derivs(p_arr, q_arr, lam_arr, n_arr, kind, max_deg):
    func = radial_j_field if kind == "field" else radial_j_sq
    funcs = [func]
    if max_deg >= 1:
        funcs.append(jax.grad(func, argnums=1))
    for _ in range(2, max_deg + 1):
        funcs.append(jax.jacfwd(funcs[-1], argnums=1))
    return tuple(jax.vmap(g)(p_arr, q_arr, lam_arr, n_arr) for g in funcs)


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


def ao_matrices(geometry, basis, cpp_center, alpha, lam, n, core_cutoff=None):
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
        d_field = batch_derivs(
            p_arr[sel], q_arr[sel], lam_arr[sel], n_arr[sel], "field", lsum + 1
        )
        d_sq = batch_derivs(
            p_arr[sel], q_arr[sel], lam_arr[sel], n_arr[sel], "sq", lsum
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
                        pref * primitive_field(entry["pvec"], entry["qvec"], entry["p"], entry["field"], comp_a, comp_b, a, b)
                    )
                    u2 = u2.at[idx_a, idx_b].add(
                        pref * primitive_sq(entry["pvec"], entry["p"], entry["sq"], comp_a, comp_b, a, b)
                    )
    return u, u2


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
              core_indices, charges, delta_c=None, n_c=None):
    u, u2 = ao_matrices(geometry, basis, cpp_center, alpha, lam, n)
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
               core_indices, charges, delta_c=None, n_c=None):
    return cpp_terms(
        geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
        core_indices, charges, delta_c, n_c,
    )["energy"]


def cpp_gradient(geometry, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
                 core_indices, charges, delta_c=None, n_c=None):
    fun = lambda g: cpp_energy(
        g, dm_alpha, dm_beta, basis, cpp_center, alpha, lam, n,
        core_indices, charges, delta_c, n_c,
    )
    return jax.grad(fun)(geometry)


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
