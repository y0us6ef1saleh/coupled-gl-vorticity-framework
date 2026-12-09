import sys; sys.path.insert(0,'.')
from blsolver.gortler_landau import landau
for tag,fsm,lam,ratio in (('m=0.3 lam=0.5 r=3',0.3,0.5,3.0),('m=0 lam=1 r=3',0.0,1.0,3.0)):
    for kw in (dict(N=60,dxi=0.02,nm=3),dict(N=80,dxi=0.02,nm=3),dict(N=60,dxi=0.01,nm=3),dict(N=60,dxi=0.02,nm=4)):
        r=landau(fsm,0.0,lam,ratio,amps=(0.004,0.008,0.016),span=1.0,**kw);print(tag,kw,'gamma=%.5f beta0=%.4f beta2=%.4f'%(r['gamma'],r['beta0'],r['beta2']),flush=True)
