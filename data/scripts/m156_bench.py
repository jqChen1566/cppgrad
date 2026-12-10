"""M156 benchmark: six production systems, eager vs geom vs geom+cache.

Usage:
  python m156_bench.py --package PKG --system cah_small --kernel eager --repeats 5 --out out.json
"""
import argparse, inspect, json, os, sys, time
import numpy as np

CORE = [0, 1]
CHARGES = [2.0, 1.0]
SYSTEMS = {
    "cah_small": ("Ca", 4.0, "small"),
    "srh_small": ("Sr", 4.2, "small"),
    "bah_small": ("Ba", 4.5, "small"),
    "cah_medium": ("Ca", 4.0, "medium"),
    "srh_medium": ("Sr", 4.2, "medium"),
    "bah_medium": ("Ba", 4.5, "medium"),
}

def timed(fn, repeats):
    vals = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        vals.append(time.perf_counter() - t0)
    return out, vals

def stats(vals):
    v = np.asarray(vals, dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    return {"median": float(np.median(v)), "iqr": float(q3 - q1),
            "min": float(v.min()), "max": float(v.max()),
            "all": [float(x) for x in v]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--kernel", default="eager")
    ap.add_argument("--cache", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    load0 = list(os.getloadavg())
    sys.path.insert(0, args.package)
    import cppgrad
    from cppgrad.core import ao_matrices, cpp_gradient, extract_basis
    from cppgrad.params import load_cpp_params
    from cppgrad.scf import build_diatomic_medium
    from cppgrad.scf_cpp import CPP_ROHF, build_diatomic, run_cpp_rohf

    metal, bond, size = SYSTEMS[args.system]
    mol = (build_diatomic_medium(metal, bond) if size == "medium"
           else build_diatomic(metal, bond, basis_metal="stuttgart_dz", basis_h="sto-3g"))
    params = load_cpp_params(os.path.join(args.package, "params", metal + "_CPP.json"), metal)
    geom = np.asarray(mol.atom_coords(unit="Bohr"), dtype=np.float64)
    basis = extract_basis(mol)
    mf = run_cpp_rohf(mol, params, 0, CORE, CHARGES, conv_tol=1.0e-10,
                      max_cycle=200, verbose=0)
    if not mf.converged:
        raise RuntimeError("reference SCF did not converge")
    dm = np.asarray(mf.make_rdm1())
    if dm.ndim == 2:
        dm = np.array([dm * 0.5, dm * 0.5])
    dm_ref = dm

    def integral_call():
        return ao_matrices(geom, basis, 0, params["alpha"], params["lam"], params["n_e"])
    _, t_int = timed(integral_call, args.repeats)

    def scf_call():
        fresh = CPP_ROHF(mol, params, 0, CORE, CHARGES)
        fresh.conv_tol = 1.0e-10; fresh.max_cycle = 200; fresh.verbose = 0
        fresh.kernel(dm0=dm_ref)
        return float(fresh.e_tot)
    _, t_scf = timed(scf_call, args.repeats)

    kw = {}
    sig = inspect.signature(cpp_gradient).parameters
    if "kernel" in sig:
        kw["kernel"] = args.kernel
    if args.cache:
        if "cache" not in sig:
            raise RuntimeError("package does not support cache=True")
        kw["cache"] = True

    def grad_call():
        return cpp_gradient(geom, dm_ref[0], dm_ref[1], basis, 0,
                            params["alpha"], params["lam"], params["n_e"],
                            CORE, CHARGES, params.get("delta_c"),
                            params.get("n_c"), **kw)
    _, t_grad = timed(grad_call, args.repeats)

    out = {"system": args.system, "metal": metal, "size": size,
           "package": args.package, "kernel": args.kernel, "cache": bool(args.cache),
           "nao": int(mol.nao), "ndof": int(3 * mol.natm), "cycles": int(mf.cycles),
           "repeats": args.repeats, "load0": load0, "load1": list(os.getloadavg()),
           "t_integral": stats(t_int), "t_scf": stats(t_scf), "t_grad": stats(t_grad)}
    out["c"] = out["t_grad"]["median"] / out["t_scf"]["median"]
    out["N_star"] = (1.0 + out["c"]) / 2.0
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps({k: out[k] for k in ("system", "kernel", "cache", "nao",
                                          "c", "N_star")}), flush=True)
    print("t_scf", out["t_scf"]["median"], "t_grad", out["t_grad"]["median"],
          "t_int", out["t_integral"]["median"], flush=True)

if __name__ == "__main__":
    main()
