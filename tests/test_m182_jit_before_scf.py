"""M182: the CPP-ROHF terminal state must not depend on earlier JAX calls.

A preceding JAX compilation raises the process RSS.  PySCF's
``UHF.get_veff``/``RHF.get_jk`` used to choose between the incore and the
incremental direct JK path from that RSS.  In the incremental path the
cppgrad override added ``F_cpp(dm)`` on top of a baseline that already
contained ``F_cpp(dm_last)``, so the CPP Fock was counted twice and the SCF
collapsed.  The fix freezes the ERI path at construction time and strips
``F_cpp(dm_last)`` from the incremental baseline.

Fast default tests set ``mol.max_memory`` below ``nao**4/1e6`` to force the
incremental JK path; that path is independent of JAX and collapses on the old
code within a few SCF cycles.  The production-size scenarios (6s4p2d, no
memory override, real jit compile) are behind ``CPPGRAD_SLOW`` because the
compile alone takes minutes::

    CPPGRAD_SLOW=1 pytest tests/test_m182_jit_before_scf.py

Every scenario runs in its own process; the worker mode is also usable
directly::

    python tests/test_m182_jit_before_scf.py --worker jit_6s4p2d --out /tmp/j.json
"""
import argparse
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

R_BOND = 4.00
CONV_TOL = 1.0e-10
MAX_CYCLE = 200
E_PRODUCTION = -1.1807239237

SCENARIOS = {
    "clean": {"basis": "6s4p2d", "incremental": False, "pre": None},
    "incremental": {"basis": "6s4p2d", "incremental": True, "pre": None},
    "clean_small": {"basis": "small", "incremental": True, "pre": None},
    "jit_small": {"basis": "small", "incremental": True, "pre": "jit"},
    "grad_small": {"basis": "small", "incremental": True, "pre": "grad"},
    "jit_6s4p2d": {"basis": "6s4p2d", "incremental": False, "pre": "jit"},
    "grad_6s4p2d": {"basis": "6s4p2d", "incremental": False, "pre": "grad"},
}


def _build(mol_kind):
    if mol_kind == "6s4p2d":
        from cppgrad.scf import build_diatomic_medium

        return build_diatomic_medium("Ca", R_BOND, basis_h="cc-pvdz")
    from cppgrad.scf_cpp import build_diatomic

    return build_diatomic("Ca", R_BOND)


def _run_scenario(name):
    import numpy as np

    from cppgrad.params import load_cpp_params
    from cppgrad.scf_cpp import run_cpp_rohf

    spec = SCENARIOS[name]
    params = load_cpp_params(
        os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    mol = _build(spec["basis"])
    if spec["incremental"]:
        # Force the incremental JK path independently of process memory.
        # SCF.__init__ copies max_memory from the Mol.  For the 9-AO test
        # basis even 1 MB still fits the incore ERIs, so use a value below
        # nao**4/1e6 to force the direct path there as well.
        mol.max_memory = 1.0e-6

    geom = np.asarray(mol.atom_coords(unit="Bohr"))
    if spec["pre"] == "jit":
        from cppgrad.core import ao_matrices_jit, extract_basis

        basis = extract_basis(mol)
        ao_matrices_jit(geom, basis, 0, params["alpha"], params["lam"],
                        params["n_e"])
    elif spec["pre"] == "grad":
        from pyscf import scf as pyscf_scf

        from cppgrad.core import cpp_gradient, extract_basis

        base = pyscf_scf.ROHF(mol)
        base.verbose = 0
        base.conv_tol = 1.0e-10
        base.kernel()
        if not base.converged:
            raise RuntimeError("plain ROHF did not converge")
        dm = np.asarray(base.make_rdm1())
        if dm.ndim == 2:
            dm = np.array([dm * 0.5, dm * 0.5])
        basis = extract_basis(mol)
        cpp_gradient(
            geom, dm[0], dm[1], basis, 0,
            params["alpha"], params["lam"], params["n_e"],
            [0, 1], [params["core_charge"], 1.0], kernel="geom",
        )

    mf = run_cpp_rohf(
        mol, params, 0, [0, 1], [params["core_charge"], 1.0],
        conv_tol=CONV_TOL, max_cycle=MAX_CYCLE, verbose=0,
    )
    return {
        "scenario": name,
        "converged": bool(mf.converged),
        "e_tot": float(mf.e_tot),
        "cycles": int(mf.cycles),
        "mo_occ": [float(x) for x in mf.mo_occ],
        "cpp_energy": float(mf.scf_summary.get("cpp", float("nan"))),
        "eri_incore": bool(mf._eri is not None),
        "nao": int(mol.nao),
    }


def _worker(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, choices=sorted(SCENARIOS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    rec = _run_scenario(args.worker)
    with open(args.out, "w") as handle:
        json.dump(rec, handle, indent=2)
    print(json.dumps(rec, sort_keys=True))


def _launch(name, tmp_path):
    out = tmp_path / ("m182_%s.json" % name)
    env = os.environ.copy()
    env.setdefault("JAX_PLATFORMS", "cpu")
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("MKL_NUM_THREADS", "4")
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__),
         "--worker", name, "--out", str(out)],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1800,
    )
    if proc.returncode != 0:
        raise AssertionError(
            "%s worker failed with code %d\nstdout:\n%s\nstderr:\n%s"
            % (name, proc.returncode, proc.stdout[-4000:], proc.stderr[-4000:])
        )
    with open(out) as handle:
        return json.load(handle)


FAST = ("clean", "incremental", "clean_small", "jit_small", "grad_small")


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m182")
    out = {name: _launch(name, tmp) for name in FAST}
    if os.environ.get("CPPGRAD_SLOW"):
        for name in ("jit_6s4p2d", "grad_6s4p2d"):
            out[name] = _launch(name, tmp)
    return out


def _assert_same(ref, other, label):
    assert ref["converged"], "reference run did not converge: %r" % ref
    assert other["converged"], "%s did not converge: %r" % (label, other)
    delta = other["e_tot"] - ref["e_tot"]
    assert abs(delta) < 1.0e-9, (
        "%s E=%.15f, reference E=%.15f, delta=%.3e"
        % (label, other["e_tot"], ref["e_tot"], delta)
    )
    assert other["cycles"] == ref["cycles"], (
        "%s cycles=%d, reference cycles=%d"
        % (label, other["cycles"], ref["cycles"])
    )
    assert other["mo_occ"] == ref["mo_occ"], (
        "%s occupations differ from the reference run" % label)


def test_clean_reference(states):
    clean = states["clean"]
    assert clean["converged"]
    assert clean["nao"] == 35
    assert clean["eri_incore"], "clean run should take the incore JK path"
    assert abs(clean["e_tot"] - E_PRODUCTION) < 1.0e-8


def test_incremental_jk_path_matches_clean(states):
    inc = states["incremental"]
    assert not inc["eri_incore"], (
        "incremental scenario should take the direct JK path")
    _assert_same(states["clean"], inc, "incremental-JK")


def test_jit_before_scf(states):
    """ao_matrices_jit before the SCF must not change the terminal state."""
    assert not states["clean_small"]["eri_incore"], (
        "small-basis scenario should take the direct JK path")
    _assert_same(states["clean_small"], states["jit_small"],
                 "jit-before-SCF (small basis, incremental JK)")


def test_gradient_before_scf(states):
    """cpp_gradient before the SCF must not change the terminal state."""
    assert not states["clean_small"]["eri_incore"], (
        "small-basis scenario should take the direct JK path")
    _assert_same(states["clean_small"], states["grad_small"],
                 "gradient-before-SCF (small basis, incremental JK)")


def test_ks_incremental_path():
    """The UKS/ROKS incremental baseline must match the incore build."""
    import numpy as np

    from cppgrad.params import load_cpp_params
    from cppgrad.scf_cpp import build_diatomic, run_cpp_roks, run_cpp_uks

    params = load_cpp_params(
        os.path.join(ROOT, "params", "Ca_CPP.json"), "Ca")
    energies = {}
    for label, runner in (("uks", run_cpp_uks), ("roks", run_cpp_roks)):
        mol = build_diatomic("Ca", R_BOND)
        mf = runner(mol, params, xc="PBE", cpp_center=0,
                    core_indices=[0, 1],
                    charges=[params["core_charge"], 1.0],
                    conv_tol=CONV_TOL)
        assert mf.converged, "%s incore run did not converge" % label
        assert mf._eri is not None
        energies[label] = float(mf.e_tot)

        mol = build_diatomic("Ca", R_BOND)
        mol.max_memory = 1.0e-6
        mf = runner(mol, params, xc="PBE", cpp_center=0,
                    core_indices=[0, 1],
                    charges=[params["core_charge"], 1.0],
                    conv_tol=CONV_TOL)
        assert mf.converged, "%s incremental run did not converge" % label
        assert mf._eri is None
        delta = float(mf.e_tot) - energies[label]
        assert abs(delta) < 1.0e-8, (
            "%s incremental E differs by %.3e" % (label, delta))


@pytest.mark.skipif(not os.environ.get("CPPGRAD_SLOW"),
                    reason="6s4p2d jit compile takes minutes; set CPPGRAD_SLOW=1")
def test_jit_before_scf_6s4p2d(states):
    _assert_same(states["clean"], states["jit_6s4p2d"],
                 "jit-before-SCF (6s4p2d)")


@pytest.mark.skipif(not os.environ.get("CPPGRAD_SLOW"),
                    reason="6s4p2d gradient compile takes minutes; set CPPGRAD_SLOW=1")
def test_gradient_before_scf_6s4p2d(states):
    _assert_same(states["clean"], states["grad_6s4p2d"],
                 "gradient-before-SCF (6s4p2d)")


if __name__ == "__main__":
    _worker(sys.argv[1:])
