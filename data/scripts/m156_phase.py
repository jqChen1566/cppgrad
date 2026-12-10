"""M156: split a fresh CPP-ROHF SCF into integral build and SCF cycles."""
import json, sys, time
import numpy as np
sys.path.insert(0, "<CPPGRAD_PACKAGE>")
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import CPP_ROHF, run_cpp_rohf
from cppgrad.core import ao_matrices, extract_basis, core_field
from cppgrad.params import load_cpp_params

metal = sys.argv[1] if len(sys.argv) > 1 else "Ca"
CORE = {"Ca": [0, 1], "Sr": [0, 1], "Ba": [0, 1]}
CHARGES = {"Ca": [2.0, 1.0], "Sr": [2.0, 1.0], "Ba": [2.0, 1.0]}
mol = build_diatomic_medium(metal, {"Ca": 4.0, "Sr": 4.2, "Ba": 4.5}[metal])
p = load_cpp_params(f"<CPPGRAD_PACKAGE>/params/{metal}_CPP.json", metal)
mf = run_cpp_rohf(mol, p, 0, CORE[metal], CHARGES[metal],
                  conv_tol=1e-10, max_cycle=200)
dm = np.asarray(mf.make_rdm1())
geom = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
basis = extract_basis(mol)

# warm standalone integral build, same call as the benchmark
for _ in range(2):
    t0 = time.perf_counter()
    u, u2 = ao_matrices(geom, basis, 0, p["alpha"], p["lam"], p["n_e"])
    t_int = time.perf_counter() - t0
print(json.dumps({"stage": "ao_matrices_warm", "t": round(t_int, 2)}), flush=True)

# fresh SCF exactly as in the benchmark
t0 = time.perf_counter()
fresh = CPP_ROHF(mol, p, 0, CORE[metal], CHARGES[metal])
fresh.conv_tol = 1e-10; fresh.max_cycle = 200; fresh.verbose = 0
fresh.kernel(dm0=dm)
t_fresh = time.perf_counter() - t0
print(json.dumps({"stage": "fresh_scf", "t": round(t_fresh, 2),
                  "cycles": int(fresh.cycles)}), flush=True)

# SCF with precomputed data: cycles only
fcore = core_field(geom, 0, CORE[metal], CHARGES[metal],
                   p.get("delta_c"), p.get("n_c"))
t0 = time.perf_counter()
mf2 = CPP_ROHF(mol, p, 0, CORE[metal], CHARGES[metal])
mf2._set_cpp_data([(u, u2, fcore)])
mf2.conv_tol = 1e-10; mf2.max_cycle = 200; mf2.verbose = 0
mf2.kernel(dm0=dm)
t_cycles = time.perf_counter() - t0
print(json.dumps({"stage": "scf_precomputed", "t": round(t_cycles, 2),
                  "cycles": int(mf2.cycles)}), flush=True)
