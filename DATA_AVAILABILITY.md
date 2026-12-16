# Data and code availability

Package: `cppgrad` 0.3.6.

## Version and source

- Release version: 0.3.6 (tag `v0.3.6`). The validation and benchmark data are
  at commit `51db918` (tag `v0.3.1-data`, CC BY 4.0).
- Repository: <https://github.com/jqChen1566/cppgrad>.
- Archived releases: 0.3.6 at <https://doi.org/10.5281/zenodo.25202845>;
  0.3.5 at <https://doi.org/10.5281/zenodo.25192885>;
  0.3.4 at <https://doi.org/10.5281/zenodo.25157130>;
  0.3.3 at <https://doi.org/10.5281/zenodo.25150854>;
  0.3.2 at <https://doi.org/10.5281/zenodo.25148190>;
  0.3.1 at <https://doi.org/10.5281/zenodo.25045419> (code MIT, data
  CC BY 4.0).
- Version 0.3.6 adds `cppgrad.rohf_hessian`, the total ROHF+CPP stretch Hessian
  including the CPP density response through the `S`-metric orbital
  parameterization and the analytic orbital Hessian; see
  `tests/test_m162_rohf_hessian_ad.py` and the drivers under `scripts/`. The
  non-stretch blocks of the full `6 x 6` Hessian remain limited by skeleton
  finite-difference noise.
- Version 0.3.5 adds `cppgrad.chunked_grad`, the shell-pair chunked gradient
  path used for the 19-atom timing in the manuscript. The derivative of the
  CPP energy with respect to each block is analytic; block geometry derivatives
  are central differences of the compiled kernels. `tests/test_m189_chunked_grad.py`
  checks the CaH gradient against central differences of the energy.
- Version 0.3.4 adds `cppgrad.frozen.FrozenCoreCPP_ROHF`, which holds the explicitly represented core orbitals fixed during the CPP SCF (block-diagonal Fock in the core/valence basis, valence-only optimization).
- Version 0.3.3 adds the core-density projected CPP: the SCF drivers and
  `total_gradient` accept a frozen core density `core_dm`, and the CPP is
  evaluated with the valence density `P - D_c` (see `cppgrad/projected.py` and
  `tests/test_m185_projected.py`). The unprojected path is unchanged when
  `core_dm` is omitted.
- Version 0.3.2 fixes a process-state-dependent JK path: PySCF switches from
  the incore to the incremental path when the process RSS rises above
  `max_memory*0.95`, and a preceding JAX compilation could trigger that switch
  and double count the CPP Fock. The ERI path is now frozen at construction and
  the incremental baseline is stripped of the previous CPP contribution. The
  converged values are unchanged; `tests/test_m182_jit_before_scf.py` covers
  clean, jit-before-scf, gradient-before-scf, and forced incremental paths.
- Version 0.3.1 adds the CPP-aware ROHF orbital Hessian response, the batched
  analytic integral kernel, the explicit `dm_last`/`vhf_last` sentinel
  handling, and the Cartesian-to-spherical transformation. The 0.3.1 defaults
  (eager AO matrices, Newton fallback enabled) reproduce the paper tables; the
  jitted and batched paths are opt-in.
- The CaH 6s4p2d point at 3.80 bohr converges to -1.1819887166 Hartree with the
  0.3.1 defaults. `tests/test_s10_3p80.py` exercises this value (set
  `CPPGRAD_SLOW=1` to run it).

## Environment lock (paper production)

- Python 3.13.9
- PySCF 2.12.1
- JAX 0.10.0 (CPU backend, 64-bit mode enabled by the package)
- numpy, scipy as pinned in `environment.yml`

The integral layer and fixed-density tests were additionally validated with
PySCF 2.15.1, JAX 0.10.2, and Python 3.11.17. The `get_veff` sentinel handling
covers PySCF 2.12/2.13 (`0`) and 2.14+ (`None`).

## Tables, data, and scripts

The derived data are described in `data/README.md`.

| Paper item | Data | Producing code |
|---|---|---|
| ROHF-CPP 6s4p2d $R_e$, $\omega_e$ (Table 4; scans in SI Tables S9--S13) | CaH, SrH, BaH scans | `cppgrad/scf.py`; data in `data/m156/` |
| Timing benchmark (Table 3; per-system data in SI Table S16) | `data/m156/timings/`, `data/m156/m156_summary.json` | `bench/jax_compile_timing.py` |
| CaH$_2$ optimization (SI Table S30) and 300 K NVE (SI Section S8.4) | `data/m156/cah2_opt.log`, `data/m156/nve_200steps.log` (earlier 0.1 ps pilot record) | `cppgrad/scf.py`, `cppgrad/core.py` |
| DFT+CPP scans (SI Tables S24--S25) | `data/d3_dft/` | `cppgrad/scf_cpp.py` |
| DLPNO-CCSD(T) and matched-ECP CCSD(T) (SI Tables S20--S23) | DLPNO column | ORCA 6.1.1, not `cppgrad` |
| YbF 4f-in-core scan (Table 5; SI Table S32) | `data/d2_ybf/` | `cppgrad/scf.py`, `cppgrad/contract.py` |
| g-shell, eigen, jit, CPP-Hessian checks | `data/m158/` | `tests/test_m1.py`, `tests/test_s10_3p80.py` |
| 13 element parameter files | Li ... Hg | `params/*.json`, `cppgrad/params.py` |
| Total ROHF+CPP stretch Hessian (Section S2.6) | CaH/SrH/BaH 6s4p2d frequencies | `cppgrad/rohf_hessian.py`, `scripts/full_hessian_6s4p2d.py` |
| Minimal reproducibility example (Table S10) | `examples/minimal_repro.py`, `params/Ca_CPP.json` | `cppgrad/scf.py`, `cppgrad/contract.py` |

Notes:

- The DLPNO-CCSD(T) column was produced with ORCA, not with this package; the
  comparison mixes ECP/core definitions as stated in the SI.
- The g-function gradient is validated in forward mode on the 24-AO CaH test
  (finite differences from 1e-3 to 5e-5 bohr agree at 2.6e-9 to 6.6e-12
  Hartree/bohr); the production tables do not rely on g gradients.
- Parameter files other than Ca, Sr, and Ba are provisional; see the README
  and `docs/LIMITATIONS.md`.

## Reproduction

The minimal reproducibility example reproduces the CaH 6s4p2d/cc-pVDZ energy
and analytic gradient at $R = 4.00$ bohr (Table S10) and runs from the
repository root:

```bash
python examples/minimal_repro.py
```

```bash
python -m pip install -e .
python -m pytest tests/test_multicenter.py tests/test_m1.py tests/test_dft.py -q
CPPGRAD_SLOW=1 python -m pytest tests/test_s10_3p80.py -q
```

The two-centre gradient check in `tests/test_multicenter.py` is skipped unless
`CPPGRAD_SLOW=1`; the full gradient check takes about 8 min on 8 CPU cores.
The S10 3.80 regression is also gated by `CPPGRAD_SLOW=1`.

The DFT scans, 6s4p2d production scans, and the YbF fixed-density scan require
the external ECP/basis inputs; the DLPNO comparison additionally requires ORCA
6.1.1. The package-side reproduction of the energy and gradient values does not
require ORCA.

## Contact

Jianqi Chen, chen_jianqi1566@163.com.
