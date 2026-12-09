import sys,pickle,numpy as np,time,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
f,bH,mm,times,out=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')],sys.argv[5]
A=pickle.load(open(f,'rb'));pr=A['par'];prof=P.falkner_skan(bH,ymax=30)
sol=Solver(prof,pr['Re'],pr['alpha'],pr['beta'],default_modes(2,mm),N=120);sol.ystar=pr['ystar'];sol.lam0=pr['lam0']
rec=A['rec'];T=np.array([r[0] for r in rec]);a=np.array([abs(sol.amp(r[2])) for r in rec]);rows=[]
for tt in times:
    i=int(np.where(T==tt)[0][0]);t,dU,V,E=rec[i];g=(np.log(a[i+1])-np.log(a[i-1]))/(T[i+1]-T[i-1])
    b=Dg.growth_budget(sol,dU,V,E,pert=((1,1),(1,3),(1,5)),target_im=pr['lam0'].imag)
    print("t=%d |v11|=%.3e actual %+.3e | lam0 %+.3e dU %+.3e dS %+.3e dfull %+.3e | actual-lamfull %+.2e"%(tt,a[i],g,b['lam0'],b['dU'],b['dS'],b['dfull'],g-b['lamfull']),flush=True);rows.append((tt,a[i],g,b))
pickle.dump(rows,open(out,'wb'))
