"""M156 D2: YbF/ECP60MDF CPP-ROHF geometry optimization and frequency."""
import json, sys, time
import numpy as np
from pyscf import gto, scf
from pyscf.gto.basis import parse_molpro
sys.path.insert(0, "<CPPGRAD_PACKAGE>")
from cppgrad.scf_cpp import run_cpp_rohf
from cppgrad.contract import total_gradient

ECP_TEXT = """
ECP,Yb,60,4,0;
1; 2,1.000000,0.000000;
4; 2,9.043609557635,592.068430942016; 2,4.518599231316,-37.940692217287; 2,1.499985347722,0.019534980444; 2,0.494386152574,-0.023856036836;
4; 2,7.564260362686,334.845501650621; 2,3.811792122902,-13.863816407062; 2,1.199007815899,0.066082454302; 2,0.398655538787,-0.040080800770;
4; 2,4.739704042603,90.540080632050; 2,2.382664483552,-6.633788017944; 2,1.100005407217,0.006004629698; 2,0.297449858101,-0.013732008573;
1; 2,0.245636876442,1.442730680438;
"""
ECP_YB = parse_molpro.parse_ecp(ECP_TEXT)
BASIS_YB = [
    [0,[12.222735,1.0]],[0,[8.147737,1.0]],[0,[5.078666,1.0]],
    [0,[0.734744,1.0]],[0,[0.319998,1.0]],[0,[0.070091,1.0]],[0,[0.027363,1.0]],
    [1,[7.086291,1.0]],[1,[4.723029,1.0]],[1,[1.133605,1.0]],
    [1,[0.519137,1.0]],[1,[0.227710,1.0]],[1,[0.080626,1.0]],[1,[0.02,1.0]],
    [2,[3.237970,1.0]],[2,[1.377363,1.0]],[2,[0.492827,1.0]],
    [2,[0.168078,1.0]],[2,[0.058334,1.0]],[2,[0.02,1.0]],
]
ALPHA=4.2745; RHO=1.476; HARTREE_TO_CM=219474.6313705; AMU=1822.888486209
MASS={"Yb":173.045,"F":18.998403}
CHARGES=[10.0,9.0]

def build(bond):
    mol=gto.M(atom=f"Yb 0 0 0; F 0 0 {bond:.16f}",
               basis={"Yb":BASIS_YB,"F":"def2-TZVP"}, ecp={"Yb":ECP_YB},
               unit="Bohr", spin=1, charge=0, cart=True, verbose=0)
    mol.build(); return mol

P={"alpha":ALPHA,"rho":RHO,"lam":1.0/RHO**2,"n_e":1,
   "core_charge":10.0,"delta_c":None,"n_c":None}

def evaluate(bond, dm0=None, conv_tol=1.0e-10):
    mol=build(bond)
    t0=time.time()
    if dm0 is None:
        base=scf.ROHF(mol)
        base.conv_tol=1.0e-9; base.max_cycle=200; base.verbose=0
        base.kernel()
        dm0=base.make_rdm1()
    t_seed=time.time()-t0
    mf=run_cpp_rohf(mol,P,0,[0,1],CHARGES,conv_tol=conv_tol,max_cycle=100,
                    dm0=dm0,verbose=0)
    t_scf=time.time()-t0-t_seed
    dm=np.asarray(mf.make_rdm1())
    t1=time.time()
    g=np.asarray(total_gradient(mf,P,cache=True))
    t_grad=time.time()-t1
    return {"bond":float(bond),"E":float(mf.e_tot),"gz":float(g[1,2]),
            "cycles":int(mf.cycles),"conv":bool(mf.converged),
            "dm":dm,"mo_occ":[float(x) for x in mf.mo_occ],
            "S2":[float(x) for x in mf.spin_square()],
            "t_seed":round(t_seed,1),"t_scf":round(t_scf,1),"t_grad":round(t_grad,1),
            "t":round(time.time()-t0,1)}

def main():
    mol=build(4.380)
    base=scf.ROHF(mol); base.conv_tol=1.0e-9; base.max_cycle=800; base.verbose=0
    base.kernel()
    print(json.dumps({"event":"seed","plain_E":float(base.e_tot),
                      "plain_conv":bool(base.converged)}),flush=True)
    seed=base.make_rdm1()
    pts=[]
    for x in (4.40, 4.36):
        r=evaluate(x)
        print(json.dumps({k:v for k,v in r.items() if k not in('dm','mo_occ')}),flush=True)
        pts.append(r)
    hist=list(pts)
    for it in range(8):
        x0,x1=hist[-2]["bond"],hist[-1]["bond"]
        g0,g1=hist[-2]["gz"],hist[-1]["gz"]
        if abs(g1)<1e-5: break
        x2=x1-g1*(x1-x0)/(g1-g0)
        if not (4.0<x2<5.0): x2=0.5*(x0+x1)
        r=evaluate(x2)
        print(json.dumps({"event":"opt","it":it,**{k:v for k,v in r.items() if k not in('dm','mo_occ')}}),flush=True)
        hist.append(r)
    best=min([h for h in hist if abs(h["gz"])<1e-4] or hist, key=lambda h: abs(h["gz"]))
    re=best["bond"]
    fp=evaluate(re+5e-3)
    fm=evaluate(re-5e-3)
    k=(fp["gz"]-fm["gz"])/(2*5e-3)
    mu=MASS["Yb"]*MASS["F"]/(MASS["Yb"]+MASS["F"])*AMU
    omega=HARTREE_TO_CM*np.sqrt(max(k,0.0)/mu)
    out={"event":"result","Re_bohr":float(re),"Re_ang":float(re*0.529177210903),
         "E":best["E"],"g":best["gz"],"omega_cm":float(omega),"k":float(k),
         "n_scf":len(hist),"history":[{k2:v for k2,v in h.items() if k2 not in('dm','mo_occ')} for h in hist]}
    print(json.dumps(out),flush=True)

if __name__=="__main__":
    main()
