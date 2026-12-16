# Recalculation data (2026-12-16)

This directory contains derived, public data from the final recalculation
round of the cppgrad manuscript. All files are plain JSON, CSV, XYZ, or
JSONL; large process logs and raw temporary files are excluded. The data
were produced with `cppgrad` 0.3.6 (release checkout), PySCF 2.12.1, JAX
0.10.0, and Python 3.13.9 unless a file's metadata states otherwise. Internal
host names and local absolute paths were removed before publication.

## Layout

### `results/opt19_geo_run1/`, `results/opt19_history_run4.json`, `results/opt19_state_run4.json`

19-atom Ca(H2O)6^2+ geometry optimization records.

- `opt19_geo_run1/summary.json`: final optimization summary (`nfev = 14`,
  `E_final = -456.453192945958` Ha, `gmax = 3.668e-5` Ha/bohr,
  `grms = 1.286e-5` Ha/bohr, elapsed 1,772.6 s).
- `opt19_geo_run1/history.json`: per-evaluation energies, gradients, positions,
  SCF/gradient timings, and cycle counts for the final 14-evaluation segment.
- `opt19_geo_run1/start.xyz`, `final.xyz`, `final_coords_bohr.txt`: initial
  and final geometries of that segment.
- `opt19_history_run4.json`, `opt19_state_run4.json`: preceding 81-record
  optimization history and optimizer state snapshot (as stored by the working
  run). The merged history used for Figure S1 is also available as
  `examples/manuscript_figures/data/m191_opt_history_full.json`.
- Manuscript locations: main text Section 5.1 (Nineteen-atom gradient-driven
  optimization), SI Section S6.3, and SI Figure S1.

### `results/nve_run3/`

300 K microcanonical (NVE) trajectory of linear CaH2, 0.5 ps (1000 steps of
0.5 fs).

- `summary_analyzed.json`: analysis summary (1000 steps, 0.5 ps, total-energy
  change 4.08e-6 Ha, total-energy standard deviation 3.75e-6 Ha, mean
  temperature 298.3 K, all 1001 SCF points converged).
- `nve_timeseries.csv`: per-step time, temperature, potential/kinetic/total
  energies, `gmax`, and timing columns.
- `nve_log.jsonl`: one JSON record per step (same quantities as the CSV plus
  SCF/gradient times and wall times).
- `trajectory.xyz`: sampled trajectory frames (every 10 steps).
- `stopped_at_step.txt`: final step counter.
- Manuscript locations: main text Section 6.4 and SI Section S8.4.

### `results/dft_alpha_summary.json`, `results/dft_alpha_summary.csv`, `results/alpha_scan_results.json`, `results/cao_rohf_ref.json`, `results/locate_results.json`, `results/locate2_results.json`

Self-consistent CPP-DFT alpha scans.

- `alpha_scan_results.json`: raw five-point scan points (systems CaH/CaO,
  functionals PBE/B3LYP, UKS/ROKS, alpha values, SCF convergence).
- `dft_alpha_summary.json` and `dft_alpha_summary.csv`: fitted quartic
  summaries (Re, omega_e, E_min, E_cpp, differences vs ROHF-CPP and experiment,
  dE vs alpha = 0).
- `cao_rohf_ref.json`: ROHF-CPP CaO references (hydride parameters and
  calibrated F/O parameters).
- `locate_results.json`, `locate2_results.json`: preliminary shift-window
  location scans for the CaH/CaO alpha scans.
- Manuscript locations: SI Section S8.1 and SI Table S25 (`tab:dft-alpha`).

### `results/identifiability_map.json`, `results/identifiability_profile.csv`, `results/ridge_path.csv`, `results/grid_Ca.json`

Identifiability analysis of the CaF/CaO force-residual surface in
(`alpha`, `rho`).

- `grid_Ca.json`: 64-point grid and 3x3 local refinement residuals.
- `identifiability_map.json`: minima, near-valley points, local quadratic fit,
  Jacobian summary, valley/profile tables, and ridge path.
- `identifiability_profile.csv`: best `rho` and quadratic model per `alpha`.
- `ridge_path.csv`: ridge-regularized path shrunk toward the local start or
  toward the hydride prior.
- Manuscript locations: SI Section S8.3 and SI Figure S2.
- Note: `identifiability_map.json` and `grid_Ca.json` are byte-identical to
  `examples/manuscript_figures/data/identifiability_map.json` and
  `examples/manuscript_figures/data/identifiability_grid_ca.json`,
  respectively; both copies are kept here so the recalc snapshot is
  self-contained.

### `results/collapse_diagnostic.json`, `results/collapse_curves.csv`

Collapse diagnostic for BaF, BaO, and CaH (derived from the existing m132
curves, no new SCF).

- `collapse_diagnostic.json`: per-system summaries (metal-charge plateau,
  charge-reversal interpolation, induction-dominance point, first warning
  point, threshold definitions) and per-R rows.
- `collapse_curves.csv`: per-R `q_metal`, `q_alpha0`, `delta_q`, `E_ind`,
  `E_fluc`, `E_cpp`, `f_ind`, `dln|E_ind|/dR`, and warning flag.
- Manuscript location: main text Section 6.2 (Transferability and Collapse
  Diagnostic).

### `results/fuente_7s5p2d_Ca.json`, `results/fuente_7s5p2d_Sr.json`, `results/fuente_7s5p2d_Ba.json`

Reconstructed Fuentealba 1987 7s5p2d basis: secant gradient-root ROHF-CPP
checks for CaH, SrH, and BaH.

- Each file records the root `Re`, gradient at root, finite-difference
  frequency, points evaluated, timing, and comparison to the existing SI
  7s5p2d five-point scan values. Results: CaH 3.786974 bohr / 1292.28 cm^-1,
  SrH 4.071109 / 1183.16 cm^-1, BaH 4.287413 / 1122.44 cm^-1.
- Manuscript locations: SI Section S7 discussion of the 7s5p2d comparison and
  SI Table S34 (`tab:basischecks`, 7s5p2d entries).
- Internal `host` fields were removed from the public copies.

### `results/opt_Ca.json`, `results/opt_Sr.json`, `results/opt_Ba.json`

6s4p2d equilibrium bond lengths and harmonic frequencies from secant root
finding on the analytic CPP-ROHF gradient (Stuttgart DZ ECP, 6s4p2d metal
basis, cc-pVDZ H).

- Each file records the gradient root, residual gradient, finite-difference
  frequency, and root-finding history.
- Manuscript location: SI Table S13 (`tab:gradient-root`).
- The local checkout path in `package.root` was replaced by the placeholder
  `<cppgrad release 0.3.6 checkout>`, and internal `host` fields were removed.

## Scripts and reproduction

The data above are derived results. The public package scripts are in
`data/scripts/` and the manuscript figure scripts are in
`examples/manuscript_figures/`; the heavy recalculation drivers are part of
the archived work record and are not duplicated in this directory. The
minimal executable example is `examples/minimal_repro.py`.

## Related data

- Existing benchmark and figure snapshots: `data/README.md` and
  `examples/manuscript_figures/README.md`.
- Complete table-to-data map: `DATA_AVAILABILITY.md` at the repository root.
