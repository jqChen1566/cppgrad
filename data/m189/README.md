# M189: chunked CPP gradient timing

`geometry.json` is the 19-atom Ca(H2O)6^2+ geometry (Ca 6s4p2d, O cc-pVDZ,
H STO-3G; 132 AO; one CPP centre). `m189_h2o6_grad.py` runs the damped CPP-SCF
with the shell-pair chunked integral path and times the total gradient (PySCF
ROHF gradient plus `cppgrad.chunked_grad.cpp_gradient_chunked`). The measured
values are in `m189_h2o6_timing.json`:

- `t_scf`: damped SCF, 89 cycles, 113.61 s (one geometry evaluation);
- `t_grad_cold`: 139.19 s; `t_grad_warm`: 127.33 s;
- `n_u = 51`, so serial central differences require
  `2 * 51 * 113.61 = 11588 s` (3.22 h); `c = 1.12`, `N* = 1.06`.

The timings were taken on four pinned CPU cores with single-thread
OMP/MKL/XLA. The H STO-3G basis is a computational concession; the comparison
is internal to this basis. The block geometry derivatives use a central
difference with step 1e-4 bohr. Gradient validation against finite
differences of the chunked energy gives 1.4e-11 Hartree/bohr for CaH
(stuttgart_dz/STO-3G) and 3.0e-9 Hartree/bohr for ZnH/cc-pVDZ-PP.
