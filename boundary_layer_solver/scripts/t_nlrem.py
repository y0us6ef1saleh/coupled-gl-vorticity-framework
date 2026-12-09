import sys,numpy as np,time,warnings;warnings.filterwarnings('ignore')
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg
# channel check: paper reports nu_nl = 0.4-5% of dlam_full for 45 deg
K0=1.02056;a3,b3=K0*np.cos(np.pi/4),K0*np.sin(np.pi/4)
modes=default_modes(2,8)
sol=Solver(P.channel(),9500.,a3,b3,modes,N=64,dt=0.05)
rec=sol.run(500,2e-4,ystar=float(np.cos(21*np.pi/64)),eta_zero=True,record_every=50,verbose=False)
for t,dU,V,E in rec:
    if t in (200,350,500):
        t0=time.time();b=Dg.growth_budget(sol,dU,V,E,pert=((1,1),(1,3),(1,5),(1,7)),target_im=sol.lam0.imag if False else None)
        r=Dg.nonlinear_remainder(sol,dU,V,E,pert=((1,1),(1,3),(1,5),(1,7)),target_im=b['omega_full'])
        g=(np.log(abs(sol.amp(rec[[x[0] for x in rec].index(t)+1][2])))-np.log(abs(sol.amp(rec[[x[0] for x in rec].index(t)-1][2]))))/100 if t<500 else float('nan')
        print("t=%d dfull %+.3e nu_nl %+.3e ratio %.1f%% | g1 %+.3e lamfull %+.3e actual %+.3e [%.0fs]"%(t,b['dfull'],r['nu_nl'],100*abs(r['nu_nl']/b['dfull']),r['g1'],r['lamfull'],g,time.time()-t0),flush=True)
