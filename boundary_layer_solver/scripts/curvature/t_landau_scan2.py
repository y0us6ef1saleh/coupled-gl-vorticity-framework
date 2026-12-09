import sys,pickle; sys.path.insert(0,'/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver')
from blsolver.gortler_landau import landau
res=[]
for c in [(0.0,0.0,1.0,3.0),(0.3,0.0,1.0,3.0)]:
    r=landau(*c,amps=(0.004,0.008,0.016),span=1.0,dxi=0.01);res.append(r)
    print("m=%.1f lam=%.1f G2/G2c=%.1f | gamma=%.5f beta0=%.4f beta2=%.3f om/u=%.4f betaVS=%.1f"%(r['fsm'],r['lam'],r['ratio'],r['gamma'],r['beta0'],r['beta2'],r['om_over_u'],r['betaVS']),flush=True)
pickle.dump(res,open('curv/landau_scan2.pkl','wb'))
