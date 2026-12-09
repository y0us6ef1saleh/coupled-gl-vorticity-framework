"""e^N machinery on a numerical boundary layer: local (parallel) spatial LST on BL profiles along x, N(x; omega) = integral of -alpha_i, envelope over omega."""
import sys;sys.path.insert(0,'.')
import numpy as np, warnings;warnings.filterwarnings('ignore')
from blsolver.bl import BL
from blsolver import spatial, Grid
def local_alpha(bl,x,om,Re0,guess=None):
    """TS-like spatial eigenvalue of the local profile.  Candidates: 0.1 < c/Ue < 0.9 (excludes the free-stream mode alpha = omega/Ue, which
    appears with a spurious alpha_i ~ -7e-3 at Re~700 in the truncated domain), alpha_r > 0.  With a guess: nearest candidate; else the most unstable."""
    g=bl.grid;U=bl.at(x)['U'];U1=g.D@U;U2=g.D@U1;Ue=U[-1]
    w=spatial.spatial_eigs(g,lambda y:(U,U1,U2),Re0,om,0.0)
    w=w[(w.real>1e-4)&(abs(w.imag)<0.5)];c=om/w.real/Ue;w=w[(c>0.1)&(c<0.9)]
    if len(w)==0: return np.nan+0j
    if guess is None or not np.isfinite(guess):
        w=w[w.imag<0.03]                                   # a TS-like mode is at most weakly damped; stronger damping = continuum/other families
        return w[np.argmin(w.imag)] if len(w) else np.nan+0j
    k=np.argmin(abs(w-guess))
    return w[k] if abs(w[k]-guess)<0.5*abs(guess) else np.nan+0j
def n_curves(bl,xs,oms,Re0,verbose=False):
    """returns AL[len(oms),len(xs)] local alpha (complex) and N[len(oms),len(xs)] (trapezoid of max(-alpha_i,0)... integrated from the first station where -alpha_i>0)"""
    AL=np.full((len(oms),len(xs)),np.nan+0j)
    for io,om in enumerate(oms):
        g0=None
        for ix,x in enumerate(xs):
            try:
                a=local_alpha(bl,x,om,Re0,g0);AL[io,ix]=a;g0=a if np.isfinite(a) else None
            except Exception as e:
                g0=None
        if verbose: print('omega',om,'done',flush=True)
    N=np.zeros_like(AL.real)
    for io in range(len(oms)):
        gr=-AL[io].imag;acc=0.0;started=False
        for ix in range(1,len(xs)):
            if np.isfinite(gr[ix]) and np.isfinite(gr[ix-1]):
                if gr[ix]>0 or started: started=True;acc+=0.5*(gr[ix]+gr[ix-1])*(xs[ix]-xs[ix-1]);acc=max(acc,0.0) if False else acc
            N[io,ix]=max(acc,0)
    return AL,N
