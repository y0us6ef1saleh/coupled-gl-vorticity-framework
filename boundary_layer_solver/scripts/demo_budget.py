import sys,pickle,numpy as np,time
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
A=pickle.load(open('demo_s14.pkl','rb'));pr=A['par']
sol=Solver(P.blasius(ymax=30),pr['Re'],pr['alpha'],pr['beta'],default_modes(2,14),N=120);sol.ystar=2.0
lam0=pr['lam0'];sol.lam0=lam0
rec=A['rec'];T=np.array([r[0] for r in rec]);a=np.array([abs(sol.amp(r[2])) for r in rec])
rows=[]
for tt in (240,420,480,520,560):
    i=int(np.where(T==tt)[0][0]);t,dU,V,E=rec[i]
    g_act=(np.log(a[i+1])-np.log(a[i-1]))/(T[i+1]-T[i-1])
    t0=time.time();b=Dg.growth_budget(sol,dU,V,E,pert=((1,1),(1,3),(1,5)),target_im=lam0.imag)
    print("t=%d |v11|=%.3e actual dln|v11|/dt=%+.4e | lam0 %+.4e dU %+.4e dS %+.4e dfull %+.4e | actual-(lamfull) %+.2e  [%.0fs]"%(tt,a[i],g_act,b['lam0'],b['dU'],b['dS'],b['dfull'],g_act-b['lamfull'],time.time()-t0),flush=True)
    rows.append((tt,a[i],g_act,b))
pickle.dump(rows,open('demo_budget.pkl','wb'))
