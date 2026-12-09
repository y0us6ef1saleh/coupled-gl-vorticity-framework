"""Hess-Smith panel method (constant-strength sources + one constant vortex strength, Kutta condition) for 2-D incompressible airfoil flow,
plus NACA 4-digit geometry.  Points are ordered counter-clockwise: TE (lower) -> LE -> TE (upper)."""
import numpy as np
def naca4(code='0012',n=200,closed_te=True):
    m=int(code[0])/100;p=int(code[1])/10;t=int(code[2:])/100
    b=np.linspace(0,np.pi,n//2+1);x=0.5*(1-np.cos(b))                      # cosine spacing, LE->TE
    a4=-0.1036 if closed_te else -0.1015
    yt=5*t*(0.2969*np.sqrt(x)-0.1260*x-0.3516*x**2+0.2843*x**3+a4*x**4)
    if m==0: yc=0*x;dyc=0*x
    else:
        yc=np.where(x<p,m/p**2*(2*p*x-x**2),m/(1-p)**2*((1-2*p)+2*p*x-x**2));dyc=np.where(x<p,2*m/p**2*(p-x),2*m/(1-p)**2*(p-x))
    th=np.arctan(dyc);xu=x-yt*np.sin(th);yu=yc+yt*np.cos(th);xl=x+yt*np.sin(th);yl=yc-yt*np.cos(th)
    X=np.r_[xl[::-1],xu[1:]];Y=np.r_[yl[::-1],yu[1:]];return X,Y

def load_coords(path, n_resample=None):
    """Read airfoil coordinates from a text file (Selig format: one name line, then x y from upper TE around LE to lower TE; or Lednicer format; or plain x y pairs).
    Returns X,Y ordered lower-TE -> LE -> upper-TE (the ordering of naca4), chord-normalised to x in [0,1], closed trailing edge (a gap is closed by averaging the two TE points)."""
    rows = []
    for ln in open(path):
        t = ln.replace(',', ' ').split()
        if len(t) >= 2:
            try: rows.append((float(t[0]), float(t[1])))
            except ValueError: pass
    a = np.array(rows)
    if len(a) < 20: raise ValueError('too few coordinate rows in %s' % path)
    # Lednicer: first numeric row holds the point counts (both > 1) -> split into upper (LE->TE) and lower (LE->TE) blocks
    if a[0, 0] > 1.5 and a[0, 1] > 1.5:
        nu, nl = int(a[0, 0]), int(a[0, 1]); up = a[1:1+nu]; lo = a[1+nu:1+nu+nl]
        a = np.vstack([lo[::-1], up[1:]]) if np.allclose(lo[0], up[0], atol=1e-6) or True else a
    elif a[0, 0] < a[len(a)//2, 0]: a = a[::-1]   # file runs LE->... unexpected: keep orientation test below
    # Selig ordering: upper TE -> LE -> lower TE ; convert to lower TE -> LE -> upper TE
    i = int(np.argmin(a[:, 0]))
    if a[0, 1] > a[-1, 1] or a[:i, 1].mean() > a[i:, 1].mean(): a = a[::-1]
    a = a.copy(); c = a[:, 0].max() - a[:, 0].min(); a[:, 0] = (a[:, 0]-a[:, 0].min())/c; a[:, 1] = a[:, 1]/c
    if np.hypot(*(a[0]-a[-1])) > 1e-9:
        te = 0.5*(a[0]+a[-1]); a[0] = te; a[-1] = te
    return a[:, 0], a[:, 1]

def geom(code, n=400):
    """airfoil by NACA 4-digit code, or 'file:<path>' for a coordinate file"""
    if str(code).startswith('file:'): return load_coords(str(code)[5:])
    return naca4(code, n=n)
def _solve_ccw(X,Y,alpha_deg):
    """Hess-Smith: unknown source strengths s_j and one vortex strength g.  Velocity on the OUTER side of each panel midpoint.
    returns dict with xm,ym,Vt (tangential velocity along the CCW ordering), cp, gamma, ..."""
    N=len(X)-1;al=np.radians(alpha_deg);dx=np.diff(X);dy=np.diff(Y);l=np.hypot(dx,dy);t=np.c_[dx,dy]/l[:,None];nl=np.c_[-t[:,1],t[:,0]]  # left (inward) normal
    nout=-nl;xm=0.5*(X[1:]+X[:-1]);ym=0.5*(Y[1:]+Y[:-1]);Ui=np.array([np.cos(al),np.sin(al)])
    Vs=np.zeros((N,N,2));Vv=np.zeros((N,N,2))                                   # [i,j,:]: velocity at i from unit source / vortex on j
    for j in range(N):
        rx=xm-X[j];ry=ym-Y[j];xi=rx*t[j,0]+ry*t[j,1];eta=rx*nl[j,0]+ry*nl[j,1]
        r1=np.hypot(xi,eta);r2=np.hypot(xi-l[j],eta)
        with np.errstate(all='ignore'):
            u=np.log(r1/r2)/(2*np.pi);v=(np.arctan2(eta,xi-l[j])-np.arctan2(eta,xi))/(2*np.pi)
        u[j]=0.0;v[j]=-0.5                                                       # self term, outer side
        Vs[:,j,:]=u[:,None]*t[j]+v[:,None]*nl[j]
        uv=-v;vv=u;Vv[:,j,:]=uv[:,None]*t[j]+vv[:,None]*nl[j]
    An=np.einsum('ijc,ic->ij',Vs,nout);Bn=np.einsum('ijc,ic->ij',Vv,nout).sum(1)
    At=np.einsum('ijc,ic->ij',Vs,t);Bt=np.einsum('ijc,ic->ij',Vv,t).sum(1)
    A=np.zeros((N+1,N+1));rhs=np.zeros(N+1)
    A[:N,:N]=An;A[:N,N]=Bn;rhs[:N]=-(nout@Ui)
    A[N,:N]=At[0]+At[N-1];A[N,N]=Bt[0]+Bt[N-1];rhs[N]=-((t[0]+t[N-1])@Ui)
    sol=np.linalg.solve(A,rhs);sg=sol[:N];g=sol[N]
    Vt=t@Ui+At@sg+Bt*g
    return dict(xm=xm,ym=ym,Vt=Vt,cp=1-Vt**2,gamma=g,l=l,sigma=sg,X=X,Y=Y,t=t)

def solve(X,Y,alpha_deg):
    """orientation-safe wrapper: internally CCW.  Returned Vt is the velocity component along the ORDER OF THE INPUT POINTS (outer side)."""
    area=0.5*np.sum(X[:-1]*Y[1:]-X[1:]*Y[:-1])+0.5*(X[-1]*Y[0]-X[0]*Y[-1])
    if area>0: return _solve_ccw(X,Y,alpha_deg)
    r=_solve_ccw(X[::-1],Y[::-1],alpha_deg)
    out=dict(r);out['Vt']=-r['Vt'][::-1];out['cp']=1-out['Vt']**2;out['xm']=r['xm'][::-1];out['ym']=r['ym'][::-1];out['l']=r['l'][::-1];out['sigma']=r['sigma'][::-1]
    out['gamma']=-r['gamma'];out['X']=X;out['Y']=Y;out['t']=-r['t'][::-1];return out
