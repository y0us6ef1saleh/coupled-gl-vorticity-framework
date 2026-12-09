"""Upper-surface Cp(x/c) of an airfoil from the verified panel code, independent of the point ordering of the coordinate file.
usage: upper_cp.py coords alpha_deg out.csv [xlist comma-separated]
The upper surface is the branch with the larger mean y; the stagnation point is found where Vt changes sign (it may lie on either
surface: for the cambered NLF(2)-0415 at alpha=-4 it is on the upper surface at x/c=0.0039); only panels downstream of it on the upper branch are used.
Writes x_over_c,Cp_upper,Cp_lower (lower = 0 placeholder, unused)."""
import sys,numpy as np
from panel import load_coords,solve
def upper_cp(coords,alpha,xs):
    X,Y=load_coords(coords);r=solve(X,Y,alpha);Vt=r['Vt'];xm=0.5*(X[1:]+X[:-1]);ym=0.5*(Y[1:]+Y[:-1]);le=int(np.argmin(X))
    upper_after=Y[le+1:].mean()>Y[:le].mean()          # True if the upper branch comes after the LE node in the file order
    idx=np.arange(len(xm));up=(idx>=le) if upper_after else (idx<le)
    U=(Vt if upper_after else -Vt)                      # velocity toward the TE along the upper branch
    neg=np.where(up&(U<0))[0];m=up.copy()
    if len(neg):                                        # stagnation on the upper surface: drop panels up to the sign change
        m[:]=False;first=neg.max() if upper_after else neg.min();m=up&((idx>first) if upper_after else (idx<first))
    x=xm[m];cp=1-Vt[m]**2;o=np.argsort(x);xstag=x[o][0]
    return np.interp(xs,x[o],cp[o]),xstag
if __name__=='__main__':
    xs=np.array([float(v) for v in sys.argv[4].split(',')]) if len(sys.argv)>4 else np.array([0.015,0.03,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.485,0.55,0.6,0.65,0.71,0.75,0.8,0.85,0.9,0.95])
    cp,xst=upper_cp(sys.argv[1],float(sys.argv[2]),xs);print('stagnation point on the upper branch at x/c=%.4f'%xst)
    open(sys.argv[3],'w').write('x_over_c,Cp_upper,Cp_lower\n'+''.join('%.4f,%.4f,0\n'%(a,b) for a,b in zip(xs,cp)))
