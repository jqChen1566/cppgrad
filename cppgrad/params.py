import json


def load_cpp_params(path, element):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if data["element"] != element:
        raise ValueError(f"parameter file is for {data['element']}, not {element}")
    cutoff = data["cutoff"]
    if cutoff["form"] != "fuentealba_1987":
        raise ValueError(f"unsupported cutoff form: {cutoff['form']}")
    rho = float(cutoff["rho"])
    n_e = int(cutoff["n_e"])
    if rho <= 0.0:
        raise ValueError("rho must be positive")
    if n_e not in (1, 2):
        raise ValueError("n_e must be 1 or 2")
    delta_c = cutoff.get("delta_c")
    n_c = cutoff.get("n_c")
    if delta_c is not None:
        delta_c = float(delta_c)
    if n_c is not None:
        n_c = int(n_c)
    return {
        "element": data["element"],
        "core_size": int(data["core_size"]),
        "core_charge": float(data["core_charge"]),
        "alpha": float(data["alpha"]),
        "rho": rho,
        "lam": 1.0 / (rho * rho),
        "n_e": n_e,
        "delta_c": delta_c,
        "n_c": n_c,
        "source": data["source"],
    }
