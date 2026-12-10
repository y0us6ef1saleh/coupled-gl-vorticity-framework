"""Separation of the eigenshape lag from the direct nonlinear term (RESULTS section 50).
usage: lag_decomposition.py trajectory.pkl betaH mmax t1,t2,.. out.pkl
For each sampled time, with  lam = Re(lambda_full) (eigenvalue of the chain on the actual mean flow and streaks),
  g1_L2    = growth of the eigenshape state (harmonics slaved), L2 measure   (as section 9)
  g1_pt    = same state, measure |v11(y*)|                                   (new)
  act_pt   = actual d ln|v11(y*)|/dt (central difference of the stored run)
  act_L2   = actual d ln ||v11||_w /dt
and the exact identity
  act_pt = lam + nu_pt + lag_pt,  nu_pt = g1_pt - lam,  lag_pt = act_pt - g1_pt,
  lag_pt = (act_L2 - g1_L2)  [shape lag, L2]  +  (act_pt - act_L2) - (g1_pt - g1_L2)  [measure term]."""
import sys,pickle,numpy as np,warnings,os;warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
f,bH,mm,times,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')],sys.argv[5]
A=pickle.load(open(f,'rb'));pr=A['par'];prof=P.falkner_skan(bH,ymax=30)
sol=Solver(prof,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,mm),N=120);sol.ystar=pr.get('ystar',2.0);sol.lam0=pr['lam0']
rec=A['rec'];T=np.array([r[0] for r in rec])
pt=np.array([np.log(abs(sol.amp(r[2]))) for r in rec])
l2=np.array([0.5*np.log((sol.w@abs(r[2][(1,1)])**2).real) for r in rec])
pert=((1,1),(1,3),(1,5));rows=[]
for tt in times:
    i=int(np.where(T==tt)[0][0]);t,dU,V,E=rec[i];dt=T[i+1]-T[i-1]
    apt=(pt[i+1]-pt[i-1])/dt;al2=(l2[i+1]-l2[i-1])/dt
    b=Dg.growth_budget(sol,dU,V,E,pert=pert,target_im=pr['lam0'].imag)
    r=Dg.nonlinear_remainder(sol,dU,V,E,pert=pert,target_im=b['omega_full'],hsign=+1)
    # g_inst: EXACT instantaneous growth of the stored state (full right-hand side, no time differencing).
    # glin: growth of the same wave shape under the LINEAR chain (actual dU and streaks, harmonics n>=2 and wave modes outside `pert` removed).
    from blsolver.diagnostics import _rhs_chain
    ys=sol.ystar;vs=sol.grid.interp(V[(1,1)],ys)
    di=_rhs_chain(sol,dU,V,E,list(pert))[(1,1)][0];ginst=(sol.grid.interp(di,ys)/vs).real
    Vl={m:(V[m].copy() if (m[0]==0 or m in pert) else 0*V[m]) for m in V};El={m:(E[m].copy() if (m[0]==0 or m in pert) else 0*E[m]) for m in E}
    dl=_rhs_chain(sol,dU,Vl,El,list(pert))[(1,1)][0];glin=(sol.grid.interp(dl,ys)/vs).real
    fd_err=apt-ginst
    lam=r["lamfull"];nup=r['g1_point']-lam;lagp=ginst-r['g1_point'];lag2=al2-r['g1'];meas=lagp-lag2
    nact=ginst-glin;print("   exact split of g_inst %+.3e: lam %+.3e + linear shape lag (glin-lam) %+.3e + direct nonlinear at actual shape %+.3e | direct nonlinear at eigenshape nu_pt %+.3e | finite-difference error (act_pt-g_inst) %+.1e"%(ginst,lam,glin-lam,nact,nup,fd_err),flush=True)
    print("t=%d dfull %+.3e | nu_nl(L2) %+.3e nu_nl(pt) %+.3e | lag_pt %+.3e = shape lag(L2) %+.3e + measure %+.3e | act_pt %+.3e act_L2 %+.3e"%(tt,b['dfull'],r['nu_nl'],nup,lagp,lag2,meas,apt,al2),flush=True)
    rows.append((tt,b,r,apt,al2,glin,ginst))
pickle.dump(rows,open(out,'wb'))
