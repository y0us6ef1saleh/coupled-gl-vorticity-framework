import sys,pickle,numpy as np,time,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
f,bH,mm,times,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')],sys.argv[5]
A=pickle.load(open(f,'rb'));pr=A['par'];prof=P.falkner_skan(bH,ymax=30)
sol=Solver(prof,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,mm),N=120);sol.ystar=pr.get('ystar',2.0);sol.lam0=pr['lam0']
rec=A['rec'];T=np.array([r[0] for r in rec]);a=np.array([abs(sol.amp(r[2])) for r in rec]);rows=[]
for tt in times:
    i=int(np.where(T==tt)[0][0]);t,dU,V,E=rec[i];g=(np.log(a[i+1])-np.log(a[i-1]))/(T[i+1]-T[i-1])
    b=Dg.growth_budget(sol,dU,V,E,pert=((1,1),(1,3),(1,5)),target_im=pr['lam0'].imag)
    r=Dg.nonlinear_remainder(sol,dU,V,E,pert=((1,1),(1,3),(1,5)),target_im=b['omega_full'])
    lag=g-r['g1']
    print("t=%d dfull %+.3e nu_nl %+.3e (%.1f%% of |dfull|) | actual %+.3e lamfull %+.3e g1 %+.3e lag(actual-g1) %+.3e"%(tt,b['dfull'],r['nu_nl'],100*abs(r['nu_nl']/b['dfull']),g,r['lamfull'],r['g1'],lag),flush=True)
    rows.append((tt,b,r,g))
pickle.dump(rows,open(out,'wb'))
