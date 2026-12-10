# Scope and limitations

This file records the validated domain and the known boundaries of `cppgrad`.
It complements the validation section of the README; the numbers below are the
ones used in the accompanying manuscript and in the regression tests.

## Validated domain

- SCF drivers: ROHF, UKS, and ROKS with large-core effective core potentials
  (ECPs) and closed-shell ionic cores.
- Elements: groups 1, 2, and 12. Ca, Sr, and Ba parameters are validated
  against reference bond lengths and frequencies. Parameters for the other
  elements are provisional: their static polarizabilities were taken from the
  Mitroy-Safronova-Clark compilation and were not independently re-fitted.
- The hydride-calibrated parameters do not transfer quantitatively to F or O
  ligands. CaF, SrF, CaO, and SrO are over-shortened by 0.08-0.16 Angstrom, and
  the BaF and BaO CPP-SCF collapse to charge-transfer solutions. F/O-specific
  parameters require a separate calibration.
- The 1987 6s4p2d metal basis is retained because no correlation-consistent
  PP basis with a paired CPP exists for the large-core SDF ECPs used here.

## Gradients and frequencies

- The analytic nuclear gradient is valid at a converged variational SCF point.
  There is no coupled-perturbed response solver for non-variational
  wavefunctions, and there is no analytic gradient for correlated
  wavefunctions.
- The CPP-aware ROHF orbital Hessian is implemented: `CPP_ROHF.gen_response`
  adds `alpha * [-Tr(dP u) u + sum_x u_x dP_s u_x]`, and the response kernel
  agrees with finite differences of the CPP Fock matrix to 4e-18. At CaH
  6s4p2d, 3.80 bohr, the 67-dimensional orbital Hessian is positive definite
  and a 15-point regression reproduces the production energies to 5.8e-15.
- A full ROHF analytic Hessian (ROHF CPHF) is not yet available. The
  frequencies reported in the paper therefore use finite differences of the
  analytic gradient. A finite-difference check of the Hessian-vector product
  against a naive rotational finite difference differs by 2.7e-5; the same
  difference is present with the CPP response disabled, so it originates in
  the base ROHF/SOSCF Hessian or the finite-difference gauge, not in the CPP
  term.
- The gradient is assembled from the skeleton derivative and the Pulay term;
  no CPHF is required because the energy is variational at the SCF point.

## Integral layer

- Cartesian Gaussian functions with angular momentum through g (l <= 4).
- F functions (l = 3) are fully validated for production. G functions (l = 4)
  are implemented and their gradients are validated in forward mode on a
  24-AO CaH test: five finite-difference steps from 1e-3 to 5e-5 bohr agree
  with the analytic gradient at 2.6e-9 to 6.6e-12 Hartree/bohr (the error
  scales as h^2), and a five-point radial formula agrees to 5e-15.
- Reverse-mode differentiation is not used for l >= 3 because its memory is
  prohibitive. G functions remain expensive in production (forward-mode
  compilation and memory); they are usable but costly.
- Cartesian (`cart=True`) and spherical (`cart=False`) bases are supported.
  The CPP integrals are built in the Cartesian basis; for spherical input the
  density and Fock matrix are transformed with `mol.cart2sph_coeff()`.
  Cartesian d/f/g shells carry extra s-like components, so a Cartesian SCF can
  be variationally lower than the spherical one; the CPP contribution at a
  given physical density is identical.

## Convergence and multiple solutions

- The Newton fallback is enabled by default (`newton_fallback=True`). The
  fallback reaches the production branch at multi-solution geometries where a
  level-shift-only ladder can collapse.
- Multi-solution geometries can show a branch sensitivity of about 0.02
  Hartree in energy and 0.1-0.4 bohr in bond length. Validate any new
  multi-solution geometry against an independent starting point.
- The default `ao_matrices` path is eager. `ao_matrices_jit` is opt-in for
  performance work; in separate processes its integrals and SCF terminal states
  agree with the eager path to 1e-15 (CaH 6s4p2d, 4.00-3.80 bohr, same
  occupations and cycles). Calling a jit integral or gradient before an SCF in
  the same process can still reach a pseudo-solution, so keep the eager path
  for SCF work.
- `cpp_gradient` uses `kernel='geom'` by default. The first call compiles the
  program; for repeated geometries pass `cache=True`. Without the cache, every
  call re-traces the derivative graph.

## Multiple centres and DFT

- Multiple CPP centres are supported through `centers=[...]`; the Fock, energy,
  and gradient are sums over centres. All other nuclei enter each centre's core
  field as point charges. The induced-dipole cross term between centres is not
  included; for the CaSr test at 5.0 bohr it is about 0.78 percent of the CPP
  energy and repulsive.
- The Kohn-Sham extension covers PBE, B3LYP, TPSSh, and wB97M-V. No
  DFT-consistent CPP parameter set is provided: on PBE/B3LYP densities the
  CaF/CaO residuals are not identifiable from `(alpha, rho)`, and stacking the
  ROHF-calibrated CPP on a DFT density over-contracts.

## Validation tolerances

- Overlap and field integrals: 1e-11 or better against PySCF.
- Squared-field integrals for d and f shells: 1e-7 against independent
  three-dimensional grid references (grid-limited); s and p shells: 1e-15.
- Total gradients: 1e-6 Hartree/bohr against central differences.
- With the CPP switched off: 1e-14 Hartree and 1e-9 Hartree/bohr against
  PySCF ECP results.
- CPP response kernel: 4e-18 against finite differences of the CPP Fock.

## Data and license

Code is MIT licensed. Validation and benchmark data in `data/` are CC BY 4.0.
The release is archived at <https://doi.org/10.5281/zenodo.25045419>.
