"""M156 D2: one YbF geometry per process (SCF before any JAX gradient)."""
import json, sys, time
import numpy as np
from pyscf import scf
sys.path.insert(0, "<CPPGRAD_PACKAGE>")
from m156_ybf import build, P, CHARGES
from cppgrad.scf_cpp import run_cpp_rohf
from cppgrad.contract import total_gradient

R = float(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "grad"
mol = build(R)
t0 = time.time()
base = scf.ROHF(mol)
base.conv_tol = 1.0e-9
base.max_cycle = 200
base.verbose = 0
base.kernel()
t_seed = time.time() - t0
t1 = time.time()
mf = run_cpp_rohf(mol, P, 0, [0, 1], CHARGES, conv_tol=1.0e-10,
                  max_cycle=100, dm0=base.make_rdm1(), verbose=0)
t_scf = time.time() - t1
out = {"R": R, "E": float(mf.e_tot), "conv": bool(mf.converged),
       "cycles": int(mf.cycles), "S2": [float(x) for x in mf.spin_square()],
       "t_seed": round(t_seed, 1), "t_scf": round(t_scf, 1)}
if mode == "grad":
    t2 = time.time()
    g = np.asarray(total_gradient(mf, P))
    out["gz"] = float(g[1, 2])
    out["t_grad"] = round(time.time() - t2, 1)
print(json.dumps(out), flush=True)
