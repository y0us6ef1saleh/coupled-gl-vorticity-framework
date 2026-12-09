import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
from blsolver.gortler_landau import landau
cases=[(0.0,0.0,0.5,2.0),(0.0,0.0,0.5,3.0),(0.0,0.0,1.0,3.0),(0.3,0.0,0.5,3.0),(0.3,0.0,1.0,3.0),(0.0,2e-5,0.5,3.0),(0.0,-2e-5,0.5,3.0)]
res=[]
for c in cases:
    r=landau(*c);res.append(r)
    print("m=%.1f rot=%+.0e lam=%.1f G2/G2c=%.1f | Gc2=%.3f gamma=%.5f (loc %.5f) beta0=%.4f beta2=%.3f om/u=%.4f betaVS=%.1f"%(r['fsm'],r['rot'],r['lam'],r['ratio'],r['Gc2'],r['gamma'],r['gamma_local'],r['beta0'],r['beta2'],r['om_over_u'],r['betaVS']),flush=True)
pickle.dump(res,open('curv/landau_scan.pkl','wb'))
