"""Measure JAX tracing/compilation overhead for the CPP energy and gradient.

Run from the repository root:

    python bench/jax_compile_timing.py

The script builds a CaH ROHF density once and compares:

1. direct ``cpp_energy`` calls (the first call compiles the radial kernels),
2. one ``jax.jit`` energy callable reused across geometries,
3. one direct ``cpp_gradient`` call,
4. one ``jax.jit(jax.grad(...))`` callable with the density in the closure,
   reused across geometries.

The full-gradient jit can take several minutes to compile on a CPU. Timings are
wall-clock seconds on the machine that runs the script.
"""

import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax
import jax.numpy as jnp

from cppgrad.core import cpp_energy, cpp_gradient, extract_basis
from cppgrad.params import load_cpp_params
from cppgrad.scf import run_rohf

GEOM = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
CORES = [0, 1]
CHARGES = [2.0, 1.0]


def timed(label, func):
    start = time.perf_counter()
    value = func()
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elapsed = time.perf_counter() - start
    print(f"{label:<52s} {elapsed:8.2f} s", flush=True)
    return value


def main():
    params = load_cpp_params(os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol, mf, dm_alpha, dm_beta = run_rohf(GEOM)
    basis = extract_basis(mol)

    geom = jnp.asarray(GEOM)
    dm_a = jnp.asarray(dm_alpha)
    dm_b = jnp.asarray(dm_beta)

    def energy(g, pa, pb):
        return cpp_energy(
            g, pa, pb, basis, 0,
            params["alpha"], params["lam"], params["n_e"], CORES, CHARGES,
        )

    print(f"Python {sys.version.split()[0]}, JAX {jax.__version__}, "
          f"nao = {mol.nao}")
    timed("cpp_energy, first call (kernel compile)", lambda: energy(geom, dm_a, dm_b))
    timed("cpp_energy, second call", lambda: energy(geom, dm_a, dm_b))

    energy_jit = jax.jit(energy)
    timed("jitted energy, first call (compile)", lambda: energy_jit(geom, dm_a, dm_b))
    timed("jitted energy, second call", lambda: energy_jit(geom, dm_a, dm_b))
    timed("jitted energy, displaced geometry", lambda: energy_jit(
        geom.at[1, 2].set(4.1), dm_a, dm_b))

    timed("cpp_gradient, first call", lambda: cpp_gradient(
        geom, dm_a, dm_b, basis, 0, params["alpha"], params["lam"], params["n_e"],
        CORES, CHARGES,
    ))

    grad_fn = jax.jit(jax.grad(lambda g: energy(g, dm_a, dm_b)))
    timed("jitted fixed-density grad, first call (compile)", lambda: grad_fn(geom))
    timed("jitted fixed-density grad, second call", lambda: grad_fn(geom))
    timed("jitted fixed-density grad, displaced geometry", lambda: grad_fn(
        geom.at[1, 2].set(4.1)))


if __name__ == "__main__":
    main()
