"""Isolated-mechanism comparison, temporal Galerkin vs parallel spatial NPSE at the same Re, omega/alpha, amplitude.
 mode 'harm' : fundamental + harmonics, NO mean-flow distortion      mode 'mean': fundamental + mean-flow distortion only, NO harmonics
 reports c(A) = (sigma_eff - sigma_lin)/A^2 (temporal)  and  (-c_g)(alpha_i - alpha_i,lin)/A^2 (spatial, Gaster)."""
import sys,pickle;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver import profiles as P, Solver, linear as Lin, npse, spatial, Grid
Re=float(sys.argv[1]);F=86e-6;om=F*Re;which=sys.argv[2];A0=float(sys.argv[3]);alpha_r=float(sys.argv[4]);prof=P.blasius(ymax=40)
# ---- temporal
modes=[(1,0),(2,0),(3,0)] if which=='harm' else [(1,0)]
sol=Solver(prof,Re,alpha_r,0.0,modes,N=120,y1=40,dt=0.05,stretch=10.0);g=sol.grid;D=g.D
lam,v,e=Lin.eigenvector_v_eta(g,prof,Re,alpha_r,0.0);v=v*A0/abs(1j*(D@v)/alpha_r).max()
dU=np.zeros(sol.nb);V={m:np.zeros(sol.nb,complex) for m in sol.modes};E={m:np.zeros(sol.nb,complex) for m in sol.modes};V[(1,0)]=v.astype(complex)
prev=None;T=[];A=[];dt=sol.dt;nstep=int(float(sys.argv[5])/dt)
for s in range(nstep):
    dU,prev=sol.step(dU,V,E,prev)
    if which=='harm': dU=np.zeros(sol.nb)
    if (s+1)%100==0: T.append((s+1)*dt);A.append(abs(1j*(D@V[(1,0)])/alpha_r).max())
T=np.array(T);A=np.array(A);sig=np.gradient(np.log(A),T);sl=lam.real
# ---- spatial (parallel)
gg=Grid(100,0,40,stretch=10);al=spatial.spatial_mode(gg,prof,Re,om,0.0,om/0.4+0j)
mm=[(h,0) for h in range(4)] if which=='harm' else [(0,0),(1,0)]
Hh=3 if which=='harm' else 1
N=npse.NPSE(Re,omega=om,N=100,H=Hh,mode='parallel',stretch=10.0,modes=mm);a,st=N.init_fund(al,A0)
if which=='mean': pass
out=N.march(N.x0+float(sys.argv[6]),4.0,st,a,relax=0.5,maxouter=150);amp=N.amplitudes(out);A1=np.array(amp[(1,0)]);ai=np.array(out['alpha']).imag;cg=sl/(-al.imag)
print('Re %g %s: temporal sigma_lin %.5e  spatial alpha_i,lin %.5e  c_g=%.4f  nonconv %d'%(Re,which,sl,al.imag,cg,(~out['conv']).sum()))
for Ai in (0.01,0.015,0.02,0.03,0.04):
    it=np.argmin(abs(A-Ai));ix=np.argmin(abs(A1-Ai))
    if abs(A[it]-Ai)/Ai>0.1 or abs(A1[ix]-Ai)/Ai>0.1: continue
    ct=(sig[it]-sl)/A[it]**2;cs=-cg*(ai[ix]-al.imag)/A1[ix]**2
    print('  A=%.3f: temporal c=%+.4f (t=%.0f) | spatial c=%+.4f (x=%.0f) | ratio sp/temp %.2f'%(Ai,ct,T[it],cs,out['x'][ix]-N.x0,cs/ct))
