# Data and code availability

Package: `cppgrad` 0.2.1.

## Version and source

- Release version: 0.2.1 (multi-centre API; energy-level atomic reference is an
  optional diagnostic; the Newton fallback in `run_cpp_rohf` is opt-in and
  disabled by default because the base ROHF orbital Hessian omits the CPP
  density derivative).
- Source snapshot: 2026-12-07. This checkout has no Git metadata; the wheel and
  sdist SHA256 hashes are listed in `dist/SHA256SUMS` and identify the released
  source. If the manuscript requires a repository commit, insert the commit of
  the public repository that hosts this snapshot.
- The 0.2.1 default (one or more centres, no atomic reference, no Newton
  fallback) reproduces the 0.1.0 numbers for the paper tables; the additions
  are opt-in keywords (`centers`, `atomic_reference`, `newton_fallback`).
- Version 0.2.1 changed the default `run_cpp_rohf` convergence path: level
  shifts plus the `alpha = 0` density seed, with Newton only when
  `newton_fallback=True` is passed. 0.2.0 enabled Newton by default.

## Environment lock (paper production)

- Python 3.13.9
- PySCF 2.12.1
- JAX 0.10.0 (CPU backend, 64-bit mode enabled by the package)
- numpy, scipy as pinned in `environment.yml`

The integral layer and fixed-density tests were additionally validated with
PySCF 2.15.1, JAX 0.10.2, and Python 3.11.17. The `get_veff` sentinel handling
covers PySCF 2.12/2.13 (`0`) and 2.14+ (`None`).

## Tables and scripts

| Paper item | Data | Producing code | Version |
|---|---|---|---|
| ROHF-CPP 6s4p2d $R_e$, $\omega_e$ (Table 3) | CaH, SrH, BaH | `cppgrad/scf.py` (6s4p2d basis); scan drivers available from the authors | 0.1.0, reproduced by 0.2.1 |
| DFT+CPP scans (Table S20) | 24 functional/SCF combinations | `cppgrad/scf_cpp.py`; scan drivers available from the authors | 0.1.0 |
| DLPNO-CCSD(T) comparison (Table S26) | DLPNO column | ORCA 6.1.1, not `cppgrad`; ROHF-CPP column from the table above | external |
| Multi-centre Ca2 / Zn2 checks | fixed-density sums, `1e-14` tests | `tests/test_multicenter.py` | 0.2.1 |
| f/g integral and gradient checks | l = 3, l = 4 | `tests/test_m1.py` | 0.1.0 |
| YbF 4f-in-core scan (Table S27) | seven-point fixed-density scan | `cppgrad/contract.py`; driver available from the authors | 0.2.0 |
| 13 element parameter files | Li ... Hg | `params/*.json`; `cppgrad/params.py` | 0.1.0/0.2.1 |

Notes:

- The paper's DLPNO-CCSD(T) column was produced with ORCA, not with this
  package; the comparison mixes ECP/core definitions as stated in the SI.
- The g-function gradient is implemented but not independently validated; the
  paper's production tables do not rely on g gradients.
- Parameter files other than Ca, Sr, and Ba are provisional; see the README.

## Reproduction

```bash
python -m pip install dist/cppgrad-0.2.1-py3-none-any.whl
python -m pytest tests/test_multicenter.py tests/test_m1.py tests/test_dft.py -q
```

The DFT scans, 6s4p2d production scans, f/g scans, and the YbF fixed-density
scan require the external ECP/basis inputs; the DLPNO comparison additionally
requires ORCA 6.1.1. The package-side reproduction of the energy and gradient
values does not require ORCA. The scan drivers are available from the
corresponding author on request and will be deposited with the final version.

## Contact

Jianqi Chen, chen_jianqi1566@163.com.
