# Installation and performance notes

This note covers installation from a wheel, conda, or Docker, a minimal quick
start, and the JAX tracing and compilation cost of the CPP energy and gradient.
Section 3 gives measured numbers and recommended usage patterns.

## 1. Installation

### 1.1 Requirements

| Component | Supported range | Tested here |
|---|---|---|
| Python | 3.9 or later | 3.11.17 |
| NumPy | 1.23 or later | 2.4.6 |
| SciPy | 1.9 or later | 1.17.1 |
| PySCF | 2.4 or later | 2.15.1 (2.12.1 regression) |
| JAX | 0.4.20 or later | 0.10.2 (CPU) |

The package enables 64-bit JAX mode (`jax_enable_x64`) when `cppgrad.core` is
imported. Do not disable x64, because the CPP integrals are evaluated in
double precision.

PySCF 2.14.0 changed the `dm_last`/`vhf_last` defaults of `SCF.get_veff` from
`0` to `None`; the boundary is 2.14.0, and 2.15.1 uses the same convention. The
`get_veff` overrides in `cppgrad/scf_cpp.py` read the default from the installed
base class and translate the sentinel: an incoming `None` is passed as `0` on
PySCF up to 2.13, and an incoming `0` is passed as `None` from 2.14.0 onward.
The same release therefore runs on both conventions, and the CPP-SCF drivers
are verified on PySCF 2.12.1 and 2.15.1. Use this fixed release for PySCF 2.14.0
or later; pinning PySCF 2.14.x is no longer necessary.

### 1.2 Install from a wheel or a source checkout

The package is not published on PyPI. Build a wheel and install it:

```bash
python -m build                       # writes dist/cppgrad-0.1.0-py3-none-any.whl
python -m pip install dist/cppgrad-0.1.0-py3-none-any.whl
```

From a source checkout:

```bash
python -m pip install .               # regular install
python -m pip install -e ".[test]"    # editable install with pytest
```

### 1.3 Conda

`environment.yml` pins Python 3.11 and installs the runtime stack from
conda-forge, then installs the package in editable mode:

```bash
conda env create -f environment.yml
conda activate cppgrad
```

The editable install assumes that the command is run from the directory that
contains `pyproject.toml`. If the environment is created elsewhere, install the
package afterwards with `python -m pip install -e /path/to/m1_cppgrad`.

### 1.4 Docker

The Dockerfile uses `python:3.11-slim`, installs `libgomp1` for the PySCF
wheels, installs PySCF, JAX, NumPy, SciPy, and the package with pip, and runs a
parameter-loading smoke test during the build:

```bash
docker build -t cppgrad:0.1.0 .
docker run --rm cppgrad:0.1.0
docker run --rm cppgrad:0.1.0 pytest -q tests
```

Docker was not available on the machine where this release was prepared, so the
Dockerfile was not executed. The pip install path it uses is the same one that
was validated in a clean Python 3.11 virtual environment (Section 4).

### 1.5 Parameter files

The CPP parameters are JSON data, not an importable Python package. The loader
takes an explicit path:

```python
from cppgrad.params import load_cpp_params
params = load_cpp_params("params/Ca_CPP.json", "Ca")
```

A wheel installs the files under `<sys.prefix>/share/cppgrad/params`. Locate
that directory with:

```bash
python -c "import os, sysconfig; print(os.path.join(sysconfig.get_path('data'), 'share', 'cppgrad', 'params'))"
```

The Docker image sets `CPPGRAD_PARAMS=/usr/local/share/cppgrad/params`.

## 2. Quick start

### 2.1 Fixed-density CPP energy and gradient

This example runs a plain ROHF calculation to obtain a density, then evaluates
the CPP energy and its nuclear gradient at that fixed density.

```python
import os
import sysconfig

import numpy as np

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf import run_rohf

params_dir = os.path.join(sysconfig.get_path("data"), "share", "cppgrad", "params")
params = load_cpp_params(os.path.join(params_dir, "Ca_CPP.json"), "Ca")

geom = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])  # bohr
mol, mf, dm_alpha, dm_beta = run_rohf(geom)
basis = extract_basis(mol)

e_cpp = cpp_energy(
    geom, dm_alpha, dm_beta, basis, 0,
    params["alpha"], params["lam"], params["n_e"], [0, 1], [2.0, 1.0],
)
g_cpp = cpp_gradient(
    geom, dm_alpha, dm_beta, basis, 0,
    params["alpha"], params["lam"], params["n_e"], [0, 1], [2.0, 1.0],
)
print(float(e_cpp), np.asarray(g_cpp))
```

### 2.2 CPP-SCF total gradient

The full driver converges the CPP-SCF density and adds the PySCF base gradient:

```python
from cppgrad.contract import total_gradient
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf

params = load_cpp_params("params/Ca_CPP.json", "Ca")
mol = build_diatomic("Ca", 4.0)  # stuttgart_dz ECP for Ca, sto-3g for H
mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10)
grad = total_gradient(mf, params)
print(mf.e_tot, grad)
```

## 3. JAX compilation overhead

### 3.1 What the first call pays for

JAX traces the Python function, builds an XLA computation, and compiles it for
the target device. The CPP implementation contains Python loops over basis
shells, primitive pairs, and Cartesian components, so the traced graph is much
larger than the number of orbitals suggests. For the 9-orbital CaH test system,
the first `cpp_energy` call in a fresh process compiles the integral kernel and
takes about 18-21 s on a CPU; later calls take about 0.01 s. The first
`cpp_gradient` call compiles a derivative graph whose size grows with the
moment table and the angular momentum content. `cpp_gradient` uses forward mode
when any shell has l >= 3 and reverse mode otherwise; both are strongly
basis-dependent and are discussed in Section 3.2.

Two caching layers exist, with one reuse caveat:

- `cppgrad.core._batch_sfuncs` caches the jitted radial s-derivative kernels
  by `(kind, max_derivative_order, batch_shape)`. The older q-vector path
  `_batch_funcs` is retained for the reference tests and uses the same cache
  key. Changing the basis size or the batch shape triggers a new kernel
  compilation.
- `cppgrad.core._AO_JIT_CACHE` caches the jitted `ao_matrices` kernel by the
  basis structure, so repeated SCF cycles and bond-length scans with the same
  shells reuse one compiled kernel.
- A direct call to `cppgrad.core.cpp_gradient` creates a new `jax.grad`
  function on every call, so a loop over geometries rebuilds the derivative
  graph and pays the reverse-mode compilation cost repeatedly.

### 3.2 Measured costs

The following numbers were measured on Windows 11 with an Intel Core
i9-13900HX (24 cores, 32 threads, 32 GB RAM), Python 3.11.17, NumPy 2.4.6,
SciPy 1.17.1, PySCF 2.15.1, and JAX 0.10.2 on the CPU backend. The system is
CaH at 4.0 bohr with the `stuttgart_dz` ECP basis for Ca and `sto-3g` for H
(9 orbitals); rows that name another basis were measured separately. Times are
wall-clock seconds and include JAX synchronization; they vary with machine
load. The direct-call rows can be reproduced with
`bench/jax_compile_timing.py`; the reverse-mode gradient rows are from
dedicated runs.

| Call | Time |
|---|---:|
| `cpp_energy`, first call (kernel compilation) | 18-21 |
| `cpp_energy`, second call | 0.008 |
| `cpp_energy`, displaced geometry | 0.006 |
| `cpp_gradient`, first call, synthetic s/p/d basis, reverse | 438.7 |
| `cpp_gradient`, same or displaced geometry after compilation | 0.3 |
| `cpp_gradient`, first call, 9-orbital CaH basis, Windows, reverse | >1200 (stopped, ~8 GB) |
| `cpp_gradient`, first call, CaH 1f (nao 45), Linux, forward (auto) | 1505 |
| `cpp_gradient`, first call, CaH 2d basis, Linux, reverse (end-to-end test) | >2280 (not completed, ~13 GB) |

The integral kernel is jitted on first use and cached, so the direct
`cpp_energy` call is already fast on reuse (about 0.01 s); an additional outer
`jax.jit` is not required for the energy. A direct `cpp_gradient` call, in
contrast, builds a new derivative graph on every call. The graph grows with the
moment table and the angular momentum content. `cpp_gradient` therefore selects
the mode from the basis: l <= 2 uses reverse mode, and any l >= 3 uses forward
mode. The choice is enforced by the API: an explicit `mode='reverse'` request on
a basis with l >= 3 raises `ValueError`.

On this Windows machine a synthetic s/p/d basis compiled in reverse mode in
438.7 s and then ran in 0.3 s, while the 9-orbital CaH basis had not finished
after 20 min and reached about 8 GB resident memory. On Linux, the CaH 1f case
(nao = 45) completed in forward mode in 1505 s including compilation. A forced
reverse-mode run on the same CaH 1f case exceeded 30 min and reached about
125 GB resident memory before it was terminated; that measurement is why
reverse mode is refused for l >= 3. Reverse mode on a production CaH 2d basis
on a shared Linux machine exceeded 38 min (~13 GB) in an end-to-end test
gradient and was not completed. Measure the first compile on the target basis
and platform before committing to a scan.

### 3.3 Reuse one compiled callable

For a scan or a geometry optimization, create the differentiated callable once
and pass geometry and density matrices as arguments:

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
# For bases with any l >= 3, use jax.jit(jax.jacfwd(energy, argnums=0)).

for geom_i, dm_a_i, dm_b_i in scan:
    grad_i = grad_fn(geom_i, dm_a_i, dm_b_i)
```

The first call to `grad_fn` performs the compilation described in Section 3.2;
for the CaH basis used there it can take many minutes. For bases with any l >= 3
shell, build the forward-mode callable shown in the comment instead of the
reverse-mode one; `cpp_gradient` makes the same choice automatically. The
callable is recompiled only when the shape or dtype of an argument changes.
Changing the number of basis functions, the number of atoms, or the JAX platform
triggers a new compilation.

If the density is fixed for all geometries (for example, a finite-difference
check of the skeleton derivative), the density can be captured in the closure:

```python
grad_fn = jax.jit(jax.grad(lambda g: energy(g, dm_alpha, dm_beta)))
```

This produces a smaller graph because XLA can treat the density as a constant.
The trade-off is that a new density requires a new callable and a new
compilation.

### 3.4 Do not capture changing constants in a closure

Python values captured by a jitted function are baked into the compiled code.
JAX caches the compilation by the shapes and dtypes of the arguments, not by
the values of captured Python variables. If a closure captures `alpha`, `lam`,
`n_e`, the CPP center, or the core list and one of those values changes, a
reused jitted callable may silently keep the old value.

Use one of these patterns instead:

- Rebuild the callable when a parameter changes:
  `grad_fn = make_grad(alpha_new, lam_new)`.
- Pass the changing quantity as a traced array argument, for example
  `alpha` as a `jnp` scalar, and include it in `argnums` only if a derivative
  with respect to it is needed.

Fixed values such as the basis, the molecular geometry shape, and the
quadrature grid can stay in the closure.

### 3.5 Persistent compilation cache

JAX can store compiled executables on disk and reuse them across processes.
Set the cache directory before the first compilation:

```python
import jax

jax.config.update("jax_compilation_cache_dir", "/path/to/jax-cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
```

The equivalent environment variables are `JAX_COMPILATION_CACHE_DIR` and
`JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS`. The minimum compile time is set
to zero here so that the small CPP kernels are also cached. The cache key
includes the JAX version, the platform, and the compiled function, so clear the
directory after upgrading JAX.

For a batch workflow, run one warm-up call per basis size and platform, then
reuse the cache in subsequent processes. The first process still pays the full
compilation cost.

### 3.6 Recommended workflow

1. Build the molecule and basis once.
2. Define the energy function with fixed basis and parameters in the closure.
3. Create `jax.jit(jax.grad(energy, argnums=0))` once and reuse it for all
   geometries and densities of the same shape.
4. Set `jax_compilation_cache_dir` in long-running or repeated workflows.
5. Avoid calling `cppgrad.core.cpp_gradient` inside a loop; it rebuilds the
   gradient graph on every call.
6. Do not mutate Python constants captured by a jitted callable; rebuild the
   callable or pass the constants as arguments.

## 4. Running the test suite

From the source tree:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

From an installed wheel, copy `tests/`, `scripts/run_m2.py`, and `params/` into
a directory that does not contain a `cppgrad/` source directory, then run
`python -m pytest -q tests`. Two test modules import `run_m2` from `scripts/`,
so that helper must be on the path; the test modules add it themselves.

The full suite performs many SCF and finite-difference cycles. On the Windows
development machine used for this release, `tests/test_m1.py` and
`tests/test_m2.py` took 471 s together, and `tests/test_m5.py` took 225 s.
`tests/test_m19_gradient_mode.py` takes about 2 s in the default configuration;
its forward-mode finite-difference check is skipped unless `CPPGRAD_SLOW=1` is
set, in which case the module takes 206-391 s depending on machine load. The
SCF-based modules run on both sides of the PySCF `get_veff` change: the
sentinel is normalized as described in Section 1.1, and the CPP-SCF tests are
verified on PySCF 2.12.1 and 2.15.1. The failures seen earlier under PySCF
2.15.1 came from the un-normalized `dm_last=0` and are fixed in this release.

On Windows, the fixed-density test that loops over the four functionals can
abort in `CVHFallocate_JKArray` when it reaches wB97M-V: PySCF requests a
1.6 GB JK workspace for this functional, and the allocation can fail in a
long-lived process even when free memory is available. The other three
functionals complete. Run the functional loop on Linux, or run each functional
in a fresh process, if this occurs.

## 5. Computational environment paragraph for the SI

The following paragraph can be adapted for the supporting information:

> All calculations were performed with cppgrad 0.1.0, using Python 3.11.17,
> NumPy 2.4.6, SciPy 1.17.1, PySCF 2.14.0, and JAX 0.10.2 on the CPU backend
> with 64-bit precision enabled. The CPP integrals were evaluated on a
> 400-point Gauss-Legendre grid with the radial variable in the range
> [0, 40]. Nuclear gradients were obtained by automatic differentiation and
> checked against central finite differences with steps between 0.001 and
> 0.002 bohr. Reported timings are wall-clock values on an Intel Core
> i9-13900HX (24 cores, 32 threads); warm timings exclude JAX tracing and
> compilation.
