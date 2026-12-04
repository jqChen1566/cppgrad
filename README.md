# cppgrad

Analytic energy gradients for the core-polarization potential (CPP) in effective-core-potential (ECP) calculations, built on PySCF and JAX.

## Overview

The CPP corrects core--valence polarization when the inner electrons are frozen in a large-core ECP. This package implements the CPP energy, its Fock contribution, and analytic nuclear gradients for restricted open-shell Hartree--Fock (ROHF) calculations. The two-electron part of the CPP is rank-one separable, so the Fock contribution and the gradient require only one-electron integrals. The nuclear gradient is assembled from the skeleton derivative and the Pulay term at the variational SCF point, without coupled-perturbed Hartree--Fock response.

## Features

- CPP energy decomposed into a scalar core--core term, a one-electron term, and a rank-one separable two-electron term.
- Semi-analytic Gaussian integrals for the field integrals `u` and the squared-field integrals `u^2` for Cartesian s, p, d, and f functions.
- Automatic differentiation of the energy with JAX for nuclear coordinates.
- ROHF SCF with CPP, an `alpha = 0` initial guess, a level-shift ladder, and Newton fallback.
- Analytic gradients: skeleton derivative plus Pulay term.
- CPP parameter files for Ca, Sr, and Ba from Fuentealba et al., J. Chem. Phys. 1987, 87, 5338.

## Requirements

- Python 3.10 or later
- numpy, scipy, jax, pyscf

Tested with PySCF 2.12.1 and JAX 0.10.0.

## Installation

```bash
pip install -e .
```

## Quick start

```python
from cppgrad.params import load_cpp_params
from cppgrad.scf_cpp import build_diatomic, run_cpp_rohf
from cppgrad.contract import total_gradient

params = load_cpp_params("params/Ca_CPP.json", "Ca")
mol = build_diatomic("Ca", 4.0)  # bond length in bohr; stuttgart_dz ECP, sto-3g for H
mf = run_cpp_rohf(mol, params, 0, [0, 1], [2.0, 1.0], conv_tol=1.0e-10)
grad = total_gradient(mf, params)
print(f"E = {mf.e_tot:.10f} Hartree")
print(grad)
```

## Validation

- Overlap and field integrals agree with PySCF to `1e-11` or better. The d- and f-shell squared-field integrals agree with independent three-dimensional grid references at `1e-7` (grid-limited); the s- and p-shell checks against one-dimensional radial references are at `1e-15`.
- Total gradients agree with central differences to within `1e-6` Hartree/bohr. With the CPP switched off, energies and gradients reproduce PySCF ECP results to `1e-14` Hartree and `1e-9` Hartree/bohr.
- Equilibrium bond lengths and harmonic frequencies for CaH, SrH, and BaH are reported in the accompanying manuscript.

## Scope and limitations

- ROHF reference; no density-functional route.
- One CPP center per calculation (the metal core); other nuclei enter the core field.
- Cartesian functions with angular momentum up to f; the supplied basis sets stop at d.
- CPP parameters are provided for Ca, Sr, and Ba.

## Citation

If you use this code, please cite the accompanying manuscript (in preparation).

## License

MIT. See `LICENSE`.
