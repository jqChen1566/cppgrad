# cppgrad validation and benchmark data

Version 0.3.1, 2026-12-10. License: CC BY 4.0 (see `DATA_LICENSE` at the
repository root); the cppgrad software is MIT-licensed.

This directory contains the derived data behind the cppgrad validation,
performance, and application results: timing records for six production
systems, the CaH2 optimization and 0.1 ps NVE runs, the YbF/ECP60MDF point
and frequency records, the PBE/B3LYP all-electron vs ECP energies, and the
g-shell / eigen/jit / CPP-Hessian checks. Raw work directories and large
intermediate files are not included. The final recalculation-round snapshot
(2026-12-16) is in `recalc_20261216/`: 19-atom optimization, 0.5 ps NVE,
CPP-DFT alpha scans, identifiability, collapse diagnostic, and gradient-root
checks; see `recalc_20261216/README.md`.

## Provenance

- Production data: cppgrad 0.3.0/0.3.1, PySCF 2.12.1, JAX 0.10.0, Python
  3.13.9; wheel tests: PySCF 2.14.0, JAX 0.10.2.
- Runs: 2026-12-09 and 2026-12-10 on a shared 64-core Linux node.
- The M156 timing ratio `c = t_grad / t_geo` uses `t_geo` = one complete
  geometry evaluation (CPP integral build plus the SCF from the converged
  density); N* = (1+c)/2.

## Layout

- `m156/timings/`: 18 JSON files, six systems (CaH/SrH/BaH x small/6s4p2d)
  x three kernels (eager/geom/geom+cache). Each file records the median and
  the five repeats of `t_integral`, `t_scf` (= t_geo), `t_grad`, `c`,
  `N*`, the SCF cycle count, and the load average.
- `m156/m156_summary.json`: aggregated D1/D2/D3/NVE summary (benchmarks,
  YbF points, DFT double counting, NVE fit).
- `m156/nve_200steps.log`: 0.1 ps NVE (200 steps, 0.5 fs) with one JSON
  record per step (`t_ps`, `e_tot`, `e_pot`, `e_kin`, `gmax`, `t_wall`).
- `m156/cah2_opt.log`: CaH2 geometry optimization (5 iterations,
  6 evaluations; final E, r, theta, gradient).
- `d2_ybf/`: YbF/ECP60MDF (4f-in-core) records: `ybf.log` (seed and the
  4.40 bohr point), `ybf_pt436.log`, `ybf_pt4415.log`, `ybf_pt4411.log`
  (per-geometry SCF and analytic gradient), `ybf_freq.log`,
  `ybf_freq2.log` (energy-curvature frequencies at 4.414678 and 4.411009
  bohr), and `ybf_diag.log` (SCF/gradient timing diagnostic).
- `d3_dft/`: PBE and B3LYP all-electron vs ECP energies, De, and E_cpp for
  CaH/SrH/BaH at the experimental Re (JSON per system).
- `m158/m158_phase_ca.log`: the t_geo phase split (ao_matrices, fresh
  SCF, SCF with precomputed data).
- `m158/m158_g_grad.log`: g-shell (l=4) forward gradient vs five FD steps
  and the five-point radial formula.
- `m158/m158_b7_eager.log`, `m158_b7_jit.log`: clean per-process carry
  scans (4.00 to 3.80 bohr) for the eager and jit integral paths.
- `m158/m159_regression15.log`: the 15-point production regression with the
  CPP-aware ROHF orbital Hessian.
- `m158/m159_hessian_eig_{with,without}_cpp.log`: 67-dimensional orbital
  Hessian eigenvalues at CaH 6s4p2d 3.80 Bohr, with and without the CPP
  response.
- `m158/m159_hvp_fd_{with,without}_cpp.log`: Hessian-vector product vs a
  naive rotational finite difference (three step sizes), with and without
  the CPP response.
- `scripts/`: reproduction scripts (`m156_bench.py`, `m156_d3.py`,
  `m156_phase.py`, `m156_ybf*.py`, `m92_md_new.py`, `m158_g_grad.py`,
  `m158_eager_jit_one.py`, `hvp_fd.py`, `hessian_eig.py`,
  `regression15.py`).

## Path desensitization

The scripts and logs were produced on local and remote machines. Absolute
paths, user names, and host names were replaced by placeholders:

- `<REMOTE_WORKDIR>`, `<REMOTE_HOME>`, `<SERVER>`, `<USER>`: remote
  computation directory, home, host, and user.
- `<CPPGRAD_PACKAGE>`: the installed/checkout cppgrad package used by the
  reproduction scripts.
- `<CPPGRAD_SOURCE>`, `<LOCAL_WORKDIR>`, `<LOCAL_HOME>`: local source
  checkout, work directory, and home.

Replace the placeholders with your own paths before running the scripts.
No credentials, tokens, or internal addresses are included.

## Reproduction

Install cppgrad 0.3.1 (from the wheel or a checkout), set the placeholders,
and run from the repository root:

```bash
python data/scripts/m156_bench.py --package <CPPGRAD_PACKAGE> \
  --system cah_medium --kernel geom --repeats 5 --out timings.json
python data/scripts/m92_md_new.py --steps 200 --tag nve
python data/scripts/m156_ybf_point.py 4.411009
python data/scripts/m156_d3.py CaH
python data/scripts/m158_g_grad.py
python data/scripts/m158_eager_jit_one.py eager   # and jit
python data/scripts/hessian_eig.py
python data/scripts/hvp_fd.py
python data/scripts/regression15.py
```

The YbF and g-shell runs are expensive (tens of minutes to hours); the
scripts print JSON records to stdout. The `m156_bench.py` script expects the
six-system table in its `SYSTEMS` dictionary and a `params/` directory in
the package.

## Notes and limitations

- The M156 timing ratios are in-process ratios measured on a shared node;
  the absolute times include the load of other users (the JSON files record
  the load average).
- The YbF 0.3.1 result uses one process per geometry so that every SCF runs
  before any JAX gradient call; carrying a CPP density or calling a jit
  integral before the SCF can change the SCF branch.
- The B7 logs are the clean per-process carry scans. The earlier
  single-process runs that called both integral paths before the SCF were
  contaminated by the jit-before-SCF pseudo-solution and are not included.
- The full Hessian-vector product differs from a naive rotational finite
  difference by 2.7e-5 both with and without the CPP response (2.71e-5 vs
  2.72e-5); the residual is due to the base ROHF/SOSCF Hessian or the FD
  gauge, not to the CPP term. The CPP response kernel itself agrees with
  finite differences of the CPP Fock to 4e-18.
