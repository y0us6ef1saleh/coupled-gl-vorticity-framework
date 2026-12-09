import sys,pickle;sys.path.insert(0,'airfoil');import numpy as np
from panel import naca4
X,Y=naca4('0012',400);N0=len(X)//2;xu=X[N0:];yu=Y[N0:];s=np.r_[0,np.cumsum(np.hypot(np.diff(xu),np.diff(yu)))]   # LE->TE
paper={'5e5':(5e5,0.7923),'3e5':(3e5,0.8591),'2e5':(2e5,0.9042),'1.5e5':(1.5e5,0.9362)}
print('Re_c   paper x_tr/c (e^N, N unspecified)   s/c    N_envelope(mine, plateau model) at that location | x/c where my N=9 | N=7')
for k,(Re,xt) in paper.items():
    try: d=pickle.load(open('airfoil_n0012_%s_pl.pkl'%k,'rb'))
    except Exception: continue
    st=np.interp(xt,xu,s);xs=d['xs']/d['sq'];env=d['N'].max(0)
    n_at=np.interp(st,xs,env) if st<=xs.max() else np.nan
    def xc(Nc):
        j=np.where(env>=Nc)[0];return np.interp(xs[j[0]],s,xu) if len(j) else np.nan
    print('%-6s %.4f  %.4f  N=%.2f | %.3f | %.3f'%(k,xt,st,n_at,xc(9),xc(7)))
