"""M156 D3: AE vs ECP DFT total energies and CPP at experimental Re."""
import json, sys
import numpy as np
from pyscf import gto, dft
sys.path.insert(0, "<CPPGRAD_PACKAGE>")
from cppgrad.scf import build_diatomic_medium
from cppgrad.scf_cpp import run_cpp_rohf
from cppgrad.params import load_cpp_params

RE = {"CaH":3.7842,"SrH":4.0546,"BaH":4.2176}
AE_BASIS = {"Ca":"cc-pVDZ","Sr":"dyall-v2z","Ba":"dyall-v2z"}
CORE = {"Ca":18,"Sr":36,"Ba":54}
PARAM = {"Ca":"Ca_CPP.json","Sr":"Sr_CPP.json","Ba":"Ba_CPP.json"}

def scf_energy(atom, basis, ecp, xc):
    mol = None
    last = None
    for spin in (1, 0):
        try:
            mol = gto.M(atom=atom, basis=basis, ecp=ecp, unit="Bohr",
                        spin=spin, charge=0, cart=True, verbose=0)
            mol.build()
            break
        except RuntimeError as exc:
            last = exc
            mol = None
    if mol is None:
        raise last
    last = None
    for cls in (dft.ROKS, dft.UKS):
        mf = cls(mol, xc=xc)
        mf.conv_tol = 1.0e-9
        mf.max_cycle = 1000
        mf.verbose = 0
        if ecp:
            mf.init_guess = "1e"
        dm0 = None
        for shift in (0.0, 0.2, 0.5, 1.0, 2.0):
            mf.level_shift = shift
            mf.kernel(dm0=dm0)
            if mf.converged:
                break
            dm0 = mf.make_rdm1()
        if mf.converged:
            return float(mf.e_tot), int(mol.nelectron), int(mol.nao), cls.__name__
        last = RuntimeError(f"{xc} did not converge for {atom} with {cls.__name__}")
    raise last

def main(sym):
    metal = sym[:-1]
    R = RE[sym]
    ae_basis = AE_BASIS[metal]
    atom_mh = f"{metal} 0 0 0; H 0 0 {R:.16f}"
    atom_m = f"{metal} 0 0 0"
    atom_h = "H 0 0 0"
    out = {"system": sym, "R": R, "ae_basis": ae_basis}
    for xc in ("PBE","B3LYP"):
        e_ae, n_ae, nao_ae, m_ae = scf_energy(atom_mh, {metal: ae_basis, "H":"cc-pVDZ"}, None, xc)
        e_ecp, n_ecp, nao_ecp, m_ecp = scf_energy(atom_mh, {metal: ae_basis, "H":"cc-pVDZ"},
                                                   {metal:"stuttgart_dz"}, xc)
        e_ae_m, _, _, _ = scf_energy(atom_m, {metal: ae_basis}, None, xc)
        e_ecp_m, _, _, _ = scf_energy(atom_m, {metal: ae_basis}, {metal:"stuttgart_dz"}, xc)
        e_h, _, _, _ = scf_energy(atom_h, {"H":"cc-pVDZ"}, None, xc)
        de_ae = e_ae_m + e_h - e_ae
        de_ecp = e_ecp_m + e_h - e_ecp
        out[xc] = {"AE_method": m_ae, "ECP_method": m_ecp,
                   "E_AE": e_ae, "E_ECP": e_ecp, "dE": e_ae - e_ecp,
                   "dE_per_core": (e_ae - e_ecp)/CORE[metal],
                   "De_AE": de_ae, "De_ECP": de_ecp,
                   "dDe": de_ae - de_ecp,
                   "n_ae": n_ae, "n_ecp": n_ecp, "nao": nao_ae}
    # CPP at the same geometry (production basis, ROHF)
    p = load_cpp_params("<CPPGRAD_PACKAGE>/params/" + PARAM[metal], metal)
    mol = build_diatomic_medium(metal, R)
    mf = run_cpp_rohf(mol, p, 0, [0,1], [2.0,1.0], conv_tol=1e-10, max_cycle=300)
    out["E_cpp_ROHF"] = float(mf._cpp_energy(np.asarray(mf.make_rdm1())))
    out["E_cpp_per_valence"] = out["E_cpp_ROHF"]/3.0
    print(json.dumps(out), flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
