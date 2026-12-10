# cppgrad

Analytic energy gradients for the core-polarization potential (CPP) in
effective-core-potential (ECP) calculations, built on PySCF and JAX.

## Overview

The CPP corrects core-valence polarization when the inner electrons are frozen
in a large-core ECP. This package implements the CPP energy, its Fock
contribution, and analytic nuclear gradients for restricted open-shell
Hartree-Fock (ROHF) and for unrestricted and restricted open-shell Kohn-Sham
(UKS/ROKS). The two-electron part of the CPP is rank-one separable, so the Fock
contribution and the gradient require only one-electron integrals. The nuclear
gradient is assembled from the skeleton derivative and the Pulay term at the
variational SCF point, without coupled-perturbed Hartree-Fock response.
Calculations may carry one or more CPP centres; the Fock, energy, and gradient
are sums over the same per-centre objects.

## Features

- CPP energy decomposed into a scalar core-core term, a one-electron term, and a
  rank-one separable two-electron term.
- Semi-analytic Gaussian integrals for the field integrals `u` and the
  squared-field integrals `u^2` for Cartesian s through g functions (l <= 4).
- Automatic differentiation of the energy with JAX for nuclear coordinates.
- CPP-SCF drivers for ROHF, UKS, and ROKS, with an `alpha = 0` initial guess, a
  level-shift ladder, and a Newton fallback enabled by default. The fallback is
  required at multi-solution geometries: the CaH 6s4p2d point at 3.80 bohr
  reaches the production branch (-1.1819887166 Hartree) only with Newton,
  whereas a level-shift-only ladder can select a collapsed branch. The base
  ROHF orbital Hessian omits the CPP density derivative, so the fallback is a
  convergence aid and CPP-aware second-order convergence remains future work;
  pass `newton_fallback=False` to disable it.
- The default AO-matrix path is eager (no XLA compilation). It reproduces the
  pre-jet production integrals and avoids branch changes at multi-solution
  geometries. The jitted path remains available as `cppgrad.core.ao_matrices_jit`
  for performance work; validate a target geometry against the eager path
  before using it.
- Multiple CPP centres through `centers=[...]`; the legacy scalar `cpp_center`
  remains for one-centre calls. The Fock, energy, and gradient are sums over
  centres.
- Analytic gradients: PySCF base gradient plus the CPP skeleton derivative;
  the density-response (Pulay) contribution is exposed separately for
  decomposition and validation.
- CPP parameter files for Li, Be, Na, Mg, K, Ca, Zn, Rb, Sr, Cd, Cs, Ba, and
  Hg. The Ca, Sr, and Ba files are the ones validated in the accompanying
  manuscript; the other files are provisional.

## Requirements

- Python 3.9 or later
- numpy, scipy, jax, pyscf

The paper's production tables were generated with PySCF 2.12.1, JAX 0.10.0,
and Python 3.13.9; see `DATA_AVAILABILITY.md` for the version lock, table map,
and reproduction paths. The integral layer and the fixed-density tests were
also validated with PySCF 2.15.1 and JAX 0.10.2 on Python 3.11.17 (CPU backend,
64-bit mode enabled by the package). PySCF 2.14.0 changed the
`dm_last`/`vhf_last` default of `get_veff` from `0` to `None`, with `2.14.0` as
the boundary. The CPP-SCF overrides now normalize both sentinels to the
convention of the installed base class, so the same release runs on PySCF
2.12/2.13 and on 2.14 or later. The fixed version is verified on PySCF 2.12.1
and 2.15.1; use it for any PySCF release from 2.14.0 onward instead of the
earlier workaround.

## Installation

The package is not published on PyPI. Install from a built wheel, from a source
checkout, with conda, or with Docker.

### From a wheel

```bash
python -m pip install cppgrad-0.3.0-py3-none-any.whl
```

### From a source checkout

```bash
python -m pip install .
# or, for development
python -m pip install -e ".[test]"
```

### With conda

```bash
conda env create -f environment.yml
conda activate cppgrad
```

### With Docker

```bash
docker build -t cppgrad:0.1.0 .
docker run --rm cppgrad:0.1.0
```

Docker is optional and was not available on the machine where this release was
prepared; the Dockerfile follows the same pip install path that is tested
outside Docker. See `docs/INSTALL_AND_PERFORMANCE.md`.

### CPP parameter files

The parameter JSON files are not imported as Python data. The loader takes an
explicit path:

```python
from cppgrad.params import load_cpp_params
params = load_cpp_params("params/Ca_CPP.json", "Ca")
```

In a source checkout the files are in `params/`. A wheel installs them under
`<sys.prefix>/share/cppgrad/params`; locate that directory with:

```bash
python -c "import os, sysconfig; print(os.path.join(sysconfig.get_path('data'), 'share', 'cppgrad', 'params'))"
```

The loader accepts any positive real `n_e`. The production-validated paths are
`n_e = 1` and `n_e = 2`. The 4f-in-core value `n_e = 0.5` (Weigand 2010) is
accepted for energy calculations: its radial integrals agree with brute-force
quadrature (28/28 checks). Its AD nuclear gradient is not validated. The
`** 0.5` cutoff is non-analytic at `u = 0`, and a 10-AO fixed-density gradient
exceeded 12 minutes. Treat `n_e = 0.5` as energy-only until a gradient
validation is available.

## Quick start

Full CPP-SCF energy and gradient for CaH at 4.0 bohr:

```python
import os
import sysconfig

from cppgrad.contract import total_gradient
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

params_dir = os.path.join(sysconfig.get_path("data"), "share", "cppgrad", "params")
# In a source checkout use params_dir = "params" instead.
params = load_cpp_params(os.path.join(params_dir, "Ca_CPP.json"), "Ca")

mol = build_diatomic("Ca", 4.0)  # bond length in bohr; stuttgart_dz ECP, sto-3g for H
mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10)
grad = total_gradient(mf, params)

print(f"E = {mf.e_tot:.10f} Hartree")
print(f"CPP energy = {mf._cpp_energy(mf.make_rdm1()):.10f} Hartree")
print(grad)
```

For a fixed-density CPP energy and gradient only (no CPP-SCF), use
`cppgrad.core.cpp_energy` and `cppgrad.core.cpp_gradient` with a density matrix
and `cppgrad.core.extract_basis(mol)`.

### SrH geometry optimization

The same API drives a bond-length optimization. The example uses the small
`stuttgart_dz`/STO-3G basis and the secant solver in `cppgrad.optimize`:

```python
import os, sysconfig
from cppgrad.optimize import optimize_bond
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic

p = os.path.join(sysconfig.get_path("data"), "share", "cppgrad", "params")
# Source checkout: p = "params"
params = load_cpp_params(os.path.join(p, "Sr_CPP.json"), "Sr")
sol, hist = optimize_bond("Sr", params, build_diatomic, 4.25, 4.20)
print(f"R_e = {sol.root:.5f} bohr, {sol.iterations} iterations, {len(hist)} evaluations")
```

The package and its optimization path are tested on the CPU backend with
Python 3.13.9, PySCF 2.12.1, JAX 0.10.0, and jaxlib 0.10.0. The integral-layer
regression is also verified with PySCF 2.15.1 and JAX 0.10.2 (Section 3.2 of
`docs/INSTALL_AND_PERFORMANCE.md`). No GPU or CUDA installation is required;
the implementation runs on the CPU backend. For the production 6s4p2d basis,
replace `build_diatomic` with `build_diatomic_custom` and pass the basis name.

## JAX compilation cost

The first JAX call in a process includes tracing and XLA compilation and can
take tens of seconds even for a small molecule. `cpp_gradient` uses
`kernel='geom'` by default: the backward pass is an analytic VJP and the energy
value is unchanged. For scans, optimizations, and MD, pass `cache=True`
(geom only) to trace the program once per basis and parameter set and execute
the stored jaxpr on later geometries:

```python
from cppgrad.contract import total_gradient

grad = total_gradient(mf, params)               # geom, re-traces each call
grad = total_gradient(mf, params, cache=True)   # reuse across geometries
```

On the CaH/SrH/BaH 6s4p2d systems the uncached geom gradient is 52-63 s per
geometry after the first call; the cached gradient is 9.8-10.7 s against a
12.4-13.3 s geometry evaluation (c = 0.77-0.83, N* < 1), and the first cached
call costs 127-129 s (trace + XLA compile). The small stuttgart_dz/STO-3G
systems show the same pattern (geom c = 1.7-2.5, cached c = 0.27-0.44).
`kernel='eager'` retains the previous AD path for comparison; its `mode`
argument (auto/reverse/forward) applies only to that path, with forward mode
when any shell has l >= 3 because reverse mode through the moment table is
memory-prohibitive on f and g shells.

For a custom jitted function (e.g., a different loss), build it once and reuse
it:

```python
import jax
from cppgrad.core import cpp_energy, extract_basis

basis = extract_basis(mol)

def energy(geom, dm_alpha, dm_beta):
    return cpp_energy(
        geom, dm_alpha, dm_beta, basis, 0,
        params["alpha"], params["lam"], params["n_e"],
        [0, 1], [2.0, 1.0],
    )

grad_fn = jax.jit(jax.grad(energy, argnums=0))  # l <= 2
# For bases with any l >= 3, build jax.jit(jax.jacfwd(energy, argnums=0)).
grad = grad_fn(geom, dm_alpha, dm_beta)  # compiled once per shape
```

The low-level example above uses the eager kernel (`cpp_energy`'s default);
pass `kernel='geom'` to use the analytic VJP in a custom function. See
`docs/INSTALL_AND_PERFORMANCE.md` for measured first-call and reuse timings,
persistent compilation cache settings, and guidance on closures.

## Validation

- Overlap and field integrals agree with PySCF to `1e-11` or better. The d- and
  f-shell squared-field integrals agree with independent three-dimensional grid
  references at `1e-7` (grid-limited); the s- and p-shell checks against
  one-dimensional radial references are at `1e-15`.
- Total gradients agree with central differences to within `1e-6`
  Hartree/bohr. With the CPP switched off, energies and gradients reproduce
  PySCF ECP results to `1e-14` Hartree and `1e-9` Hartree/bohr.
- Equilibrium bond lengths and harmonic frequencies for CaH, SrH, and BaH are
  reported in the accompanying manuscript.
- The finite-difference contract tests map to `tests/test_fd_contract.py` as
  follows: FD-01 `test_fd01_fixed_density_skeleton`, FD-02
  `test_fd02_zero_model`, FD-03 `test_fd03_total_gradient`, FD-04
  `test_fd04_pulay_diffuse`, FD-06 `test_fd06_translation_rotation`, and FD-07
  `test_fd07_convergence`. FD-05 (parameter gradients) is not applicable
  because the CPP parameters are not optimized. There is no `test_m4.py`; M4
  was the YbF/YbO pilot, not a contract test.

## Scope

`cppgrad` provides CPP energies and analytic gradients for the SCF drivers in
this package. The paper's DFT tables and ROHF-CPP columns were produced with
these drivers and the 6s4p2d/cc-pVDZ basis; the DLPNO-CCSD(T) column of the SI
comparison was produced with ORCA and is not part of `cppgrad`.

## Known limitations

- Multiple CPP centres are supported through `centers=[...]`; the Fock, energy,
  and gradient are sums over centres. The legacy scalar `cpp_center` remains
  for one-centre calls. All other nuclei enter each centre's core field as
  point charges.
- The Newton fallback is enabled by default (`newton_fallback=True`). The ROHF
  orbital Hessian now includes the CPP density response: `CPP_ROHF.gen_response`
  adds alpha * [-Tr(dP u) u + sum_x u_x dP_s u_x], and the response kernel agrees
  with finite differences of the CPP Fock to 4e-18. At CaH 6s4p2d 3.80 bohr the
  fallback reaches the production branch, the 67-dimensional orbital Hessian is
  positive definite, and a 15-point regression reproduces the production
  energies to 5.8e-15. A finite-difference check of the full Hessian-vector
  product against a naive rotational FD differs by 2.7e-5; the same difference
  is present with the CPP response disabled, so it comes from the base
  ROHF/SOSCF Hessian or the FD gauge, not from the CPP term.
- The default `ao_matrices` path is eager. `ao_matrices_jit` is opt-in for
  performance work; in separate processes its integrals and SCF terminal states
  agree with the eager path to 1e-15 (CaH 6s4p2d, 4.00-3.80 bohr, same
  occupations and cycles). Calling a jit integral or gradient before an SCF in
  the same process can still trigger the known pseudo-solution (M83), so keep
  the eager path for SCF work and validate any new multi-solution geometry
  against it.
- Cartesian Gaussian functions with angular momentum up to g (l <= 4). The f
  functions (l = 3) are fully validated for production. The g functions (l = 4)
  are implemented and their gradients are validated in forward mode on a 24-AO
  CaH test: five FD steps (1e-3 to 5e-5 bohr) agree with the analytic gradient
  at 2.6e-9 to 6.6e-12 Hartree/bohr (the error scales as h^2), and a five-point
  radial formula agrees to 5e-15. Reverse mode is not used for l >= 3 because
  its memory is prohibitive. g remains expensive in production (forward-mode
  compilation and memory); treat it as usable but costly.
- Cartesian (`cart=True`) and spherical (`cart=False`) Gaussian bases are
  supported. The CPP integrals are built in the Cartesian basis; for spherical
  input the density and Fock matrix are transformed with
  `mol.cart2sph_coeff()` (`P_cart = C P_sph C^T`, `F_sph = C^T F_cart C`).
  Cartesian d/f/g shells carry extra s-like components, so a Cartesian SCF can
  be variationally lower than the spherical one; the CPP contribution at a
  given physical density is identical.
- The gradient is valid at a converged variational SCF point. There is no
  coupled-perturbed response solver for non-variational wavefunctions.
- `cpp_gradient` uses `kernel='geom'` by default. The first call compiles the
  program; for repeated geometries pass `cache=True` (see above). Without the
  cache, every call re-traces the derivative graph.
- The `kernel='eager'` path uses `mode='auto'`: bases with any l >= 3 shell are
  differentiated in forward mode (`jax.jacfwd`); l <= 2 keeps reverse mode.
  Explicit `mode='reverse'` is refused for l >= 3 because the first compile of
  CaH 1f (nao 45) exceeded 30 min and ~125 GB RSS on Linux. Forward mode
  completed the same case in 1505 s including compilation, with cheap
  subsequent calls. The default `kernel='geom'` path does not use `mode`.
- Parameters for elements other than Ca, Sr, and Ba are provisional; their
  static polarizabilities were taken from the Mitroy-Safronova-Clark
  compilation and were not independently re-fitted.
- The `get_veff` overrides in `cppgrad/scf_cpp.py` forward only real arrays and
  omit the `dm_last`/`vhf_last` sentinels, so the installed PySCF base class
  applies its own default. The overrides no longer depend on whether that
  default is `0` or `None`.

## Citation

If you use this code, please cite the accompanying manuscript (in preparation).

## License

MIT. See `LICENSE`.
