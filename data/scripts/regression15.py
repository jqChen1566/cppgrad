"""M159: 15-point production regression with the CPP-aware ROHF Hessian."""
import json
import sys
import numpy as np

ROOT = "<CPPGRAD_SOURCE>"
sys.path.insert(0, ROOT)

from cppgrad.params import load_cpp_params
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import run_cpp_rohf

ref = json.load(open("<LOCAL_WORKDIR>/work/m129/m129_branch_search.json"))
rows = [r for r in ref["production_reproduction"] if r["tag"] == "ladder_default"]
params = {m: load_cpp_params(f"{ROOT}/params/{m}_CPP.json", m)
          for m in ("Ca", "Sr", "Ba")}
worst = 0.0
out = []
for r in rows:
    m = r["system"]
    mol = build_diatomic_medium(m, r["R"], basis_h="cc-pvdz")
    p = params[m]
    mf = run_cpp_rohf(mol, p, 0, [0, 1], [p["core_charge"], 1.0])
    d = float(mf.e_tot) - float(r["E"])
    worst = max(worst, abs(d))
    out.append({"system": m, "R": r["R"], "E": float(mf.e_tot),
                "ref": float(r["E"]), "dE": d,
                "converged": bool(mf.converged), "cycles": int(mf.cycles)})
    print(json.dumps(out[-1]), flush=True)
print(json.dumps({"worst_abs_dE": worst, "n": len(out)}), flush=True)
