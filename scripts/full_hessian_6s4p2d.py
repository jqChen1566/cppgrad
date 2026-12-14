"""M161: full 6x6 nuclear Hessian of CaH 6s4p2d at Re=3.78733.

The geometry-dependent arrays (h, eri, enuc, geom, S^(-1/2)) are arguments
of one jitted energy function, so the energy/gradient/Hessian are compiled
once and reused for all 72 skeleton and 12 mixed finite-difference points.
The Hessian is

    H_nuc = S - M^T H_XX^{-1} M,

with S = d2E/dR2 at fixed orbital coefficients, M = d2E/dR dX, and H_XX the
analytic orbital Hessian.  The S-metric parameterization includes the
overlap/Pulay terms.  Frequencies are mass-weighted with masses in electron
masses and the 219474.6313705 cm^-1 conversion.
"""
import json
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm

ROOT = os.environ.get("CPPGRAD_ROOT")
if ROOT is None:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import CPP_ROHF, run_cpp_rohf
from cppgrad.rohf_hessian import energy_functional, rotation_pairs
from cppgrad.core import cpp_energy

RE = 3.78733
DELTA = 1.0e-3
CONV = 219474.6313705
MASSES = np.array([40.078, 1.008]) * 1822.888486209

p = load_cpp_params(ROOT + "/params/Ca_CPP.json", "Ca")
t_start = time.time()
mol = build_diatomic_medium("Ca", RE, basis_h="cc-pvdz")
mf = run_cpp_rohf(mol, p, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10)
t_scf = time.time() - t_start
if not mf.converged:
    raise RuntimeError("SCF did not converge")
mo = np.asarray(mf.mo_coeff)
occ = np.asarray(mf.mo_occ)
nmo = mo.shape[1]
occ_a, occ_b, pairs = rotation_pairs(occ)
npar = len(pairs)
base = np.asarray(mol.atom_coords(unit="Bohr"))
print("SCF %.1f s  E %.10f  nao %d  npar %d  Re %.5f"
      % (t_scf, mf.e_tot, nmo, npar, base[1, 2] - base[0, 2]), flush=True)

s0 = mol.intor("int1e_ovlp")
w0, v0 = np.linalg.eigh(s0)
s0_half = jnp.asarray(v0 @ np.diag(np.sqrt(w0)) @ v0.T)
c0 = jnp.asarray(mo)
occ_a_j = jnp.asarray(occ_a)
occ_b_j = jnp.asarray(occ_b)
basis = mf.basis
centers = mf.centers
plist = mf.cpp_params_list
core_indices = list(mf.core_indices)
charges = list(mf.charges)


def unpack(x):
    xm = jnp.zeros((nmo, nmo))
    for k, (i, a) in enumerate(pairs):
        xm = xm.at[a, i].set(x[k])
        xm = xm.at[i, a].set(-x[k])
    return xm


def energy_fn(x, h, eri, enuc, geom, s_inv_sqrt):
    c = c0 @ expm(unpack(x))
    c = s_inv_sqrt @ s0_half @ c
    ca = c[:, occ_a_j]
    cb = c[:, occ_b_j]
    pa = ca @ ca.T
    pb = cb @ cb.T
    pt = pa + pb
    e = jnp.einsum("pq,pq->", h, pt)
    vj = jnp.einsum("pqrs,rs->pq", eri, pt)
    e = e + 0.5 * jnp.einsum("pq,pq->", pt, vj)
    vka = jnp.einsum("prqs,rs->pq", eri, pa)
    vkb = jnp.einsum("prqs,rs->pq", eri, pb)
    e = e - 0.5 * jnp.einsum("pq,pq->", pa, vka)
    e = e - 0.5 * jnp.einsum("pq,pq->", pb, vkb)
    for center, pp in zip(centers, plist):
        e = e + cpp_energy(
            geom, pa, pb, basis, center,
            pp["alpha"], pp["lam"], pp["n_e"],
            core_indices, charges, pp.get("delta_c"), pp.get("n_c"),
        )
    return e + enuc


def arrays_at(coords):
    m = mf.mol.copy()
    m.set_geom_(np.asarray(coords), unit="Bohr")
    m.build()
    h = np.asarray(CPP_ROHF(m, p, 0, [0, 1], [2.0, 1.0]).get_hcore())
    eri = m.intor("int2e", aosym="s1").reshape(nmo, nmo, nmo, nmo)
    enuc = float(m.energy_nuc())
    geom = np.asarray(m.atom_coords(unit="Bohr"))
    s = m.intor("int1e_ovlp")
    w, v = np.linalg.eigh(s)
    s_inv = jnp.asarray(v @ np.diag(1.0 / np.sqrt(w)) @ v.T)
    return h, eri, enuc, geom, s_inv


_arr_cache = {}


def get_arrays(coords):
    key = np.asarray(coords).tobytes()
    if key not in _arr_cache:
        _arr_cache[key] = arrays_at(coords)
    return _arr_cache[key]


x0 = jnp.zeros(npar)
e_j = jax.jit(energy_fn)
g_j = jax.jit(jax.grad(energy_fn))
h_j = jax.jit(jax.hessian(energy_fn))

# Cross-check the jitted functional against the eager one at the reference.
eager, _ = energy_functional(mf, mo=mo, occ=occ, s_metric=True, s0=s0)
e_eager = float(eager(x0))
t0 = time.time()
arr0 = get_arrays(base)
e0 = float(e_j(x0, *arr0))
print("energy jit %.12f eager %.12f diff %.2e (first call %.1f s)"
      % (e0, e_eager, abs(e0 - e_eager), time.time() - t0), flush=True)
if abs(e0 - e_eager) > 1.0e-9:
    raise RuntimeError("jitted and eager energies differ")

t0 = time.time()
hess_xx = np.asarray(h_j(x0, *arr0))
hess_xx = 0.5 * (hess_xx + hess_xx.T)
ev_xx = np.linalg.eigvalsh(hess_xx)
print("H_XX %.1f s  min eig %.4e  max eig %.4e"
      % (time.time() - t0, ev_xx.min(), ev_xx.max()), flush=True)

ndof = 3 * mol.natm


def energy_at(coords):
    return float(e_j(x0, *get_arrays(coords)))


def gradx_at(coords):
    return np.asarray(g_j(x0, *get_arrays(coords)))


t0 = time.time()
skel = np.zeros((ndof, ndof))
n_eval = 0
for a in range(ndof):
    for b in range(a, ndof):
        if a == b:
            cp = base.copy(); cp[a // 3, a % 3] += DELTA
            cm = base.copy(); cm[a // 3, a % 3] -= DELTA
            val = (energy_at(cp) - 2.0 * e0 + energy_at(cm)) / DELTA ** 2
            n_eval += 2
        else:
            # Signs are explicit: negating the index would turn -0 into +0
            # and silently zero every off-diagonal entry that involves a=0.
            def shifted(sa, sb):
                c = base.copy()
                c[a // 3, a % 3] += sa * DELTA
                c[b // 3, b % 3] += sb * DELTA
                return energy_at(c)
            val = (shifted(1, 1) - shifted(1, -1)
                   - shifted(-1, 1) + shifted(-1, -1)) / (4.0 * DELTA ** 2)
            n_eval += 4
        skel[a, b] = skel[b, a] = val
    print("skel row %d done  %.1f s  (%d energy evaluations)"
          % (a, time.time() - t0, n_eval), flush=True)

t0 = time.time()
mixed = np.zeros((ndof, npar))
for a in range(ndof):
    cp = base.copy(); cp[a // 3, a % 3] += DELTA
    cm = base.copy(); cm[a // 3, a % 3] -= DELTA
    mixed[a] = (gradx_at(cp) - gradx_at(cm)) / (2.0 * DELTA)
    print("mixed row %d done  %.1f s" % (a, time.time() - t0), flush=True)

h_nuc = skel - mixed @ np.linalg.solve(hess_xx, mixed.T)
h_nuc = 0.5 * (h_nuc + h_nuc.T)

# Mass-weighted frequencies.
dof_mass = np.repeat(np.sqrt(MASSES), 3)
hmw = h_nuc / np.outer(dof_mass, dof_mass)
ev, evec = np.linalg.eigh(0.5 * (hmw + hmw.T))
freq = np.sign(ev) * np.sqrt(np.abs(ev)) * CONV
i_stretch = int(np.argmax(np.abs(ev)))
q_stretch = evec[:, i_stretch]
lam_stretch = float(ev[i_stretch])
freq_stretch = float(freq[i_stretch])
# Cartesian stretch mode and its overlap with the relative z direction.
v_stretch = q_stretch / dof_mass
v_stretch = v_stretch / np.linalg.norm(v_stretch)
v_rel = np.zeros(ndof)
v_rel[2] = -1.0
v_rel[5] = 1.0
v_rel = v_rel / np.linalg.norm(v_rel)
overlap_rel_z = float(abs(v_stretch @ v_rel))

# Zero-mode subspace: 3 translations + 2 rotations of a linear molecule.
zero = np.zeros((5, ndof))
zero[0, 0::3] = 1.0
zero[1, 1::3] = 1.0
zero[2, 2::3] = 1.0
for i in range(mol.natm):
    x, y, z = base[i]
    zero[3, 3 * i + 1] = -z
    zero[3, 3 * i + 2] = y
    zero[4, 3 * i + 0] = z
    zero[4, 3 * i + 2] = -x
q, _ = np.linalg.qr(zero.T)
proj = q @ q.T
res = h_nuc - proj @ h_nuc @ proj
zero_block = proj @ h_nuc @ proj

result = {
    "RE_bohr": float(base[1, 2] - base[0, 2]),
    "E_Ha": float(mf.e_tot),
    "nao": int(nmo),
    "npar": int(npar),
    "delta_bohr": DELTA,
    "t_scf_s": t_scf,
    "hess_xx_min_eig": float(ev_xx.min()),
    "hess_xx_max_eig": float(ev_xx.max()),
    "skel": skel.tolist(),
    "mixed_norm": np.linalg.norm(mixed).item(),
    "h_nuc": h_nuc.tolist(),
    "eigvals": ev.tolist(),
    "freqs_cm": freq.tolist(),
    "zero_block_max": float(np.max(np.abs(zero_block))),
    "residual_max": float(np.max(np.abs(res))),
    "stretch_eigval_Ha_bohr2_me": lam_stretch,
    "stretch_freq_cm": float(freq_stretch),
    "stretch_overlap_relative_z": overlap_rel_z,
    "total_time_s": time.time() - t_start,
}
with open("full_hessian_6s4p2d.json", "w") as f:
    json.dump(result, f, indent=2)

np.set_printoptions(precision=6, suppress=True, linewidth=160)
print("\nH_nuc (Ha/bohr^2):\n", h_nuc, flush=True)
print("\neigenvalues (Ha/bohr^2/me):\n", ev, flush=True)
print("\nfrequencies (cm^-1):\n", freq, flush=True)
print("\nzero block max %.3e  residual max %.3e"
      % (np.max(np.abs(zero_block)), np.max(np.abs(res))), flush=True)
print("stretch eigenvalue %.6f Ha/(bohr^2 me)  omega %.2f cm^-1  "
      "overlap(relative z) %.4f"
      % (lam_stretch, freq_stretch, overlap_rel_z), flush=True)
print("total %.1f s" % (time.time() - t_start), flush=True)
