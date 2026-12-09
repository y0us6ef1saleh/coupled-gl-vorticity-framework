"""Linear steady Goertler-vortex marching (boundary-region / Hall-type parabolic system) on the Blasius boundary layer, concave wall.
Lengths: L=sqrt(nu x0/U) (x0 = start station), velocity U_inf, Re0=U L/nu; xi=x/x0; x_L = Re0*xi.  Wave exp(i lam z), lam in 1/L.
Unknowns (u,v,w,p) on a Chebyshev grid in y; Backward-Euler in x_L; x-derivatives only of u,v,w (u_x in continuity), x-diffusion dropped:
 u: U u_x + Ux u + V u_y + Uy v - (u_yy-lam^2 u)/Re = 0
 v: U v_x + Vx u + V v_y + Vy v + p_y - (v_yy-lam^2 v)/Re - 2 kap U u = 0     kap = -L/R (concave wall)
 w: U w_x + V w_y + i lam p - (w_yy-lam^2 w)/Re = 0
 c: u_x + v_y + i lam w = 0
Operators are linear in kap."""
import numpy as np, scipy.linalg as sl
from scipy.integrate import solve_ivp
from .gortler import cheb

def blasius():
    f0=0.332057336215196
    s=solve_ivp(lambda t,Y:[Y[1],Y[2],-0.5*Y[0]*Y[2]],[0,40],[0,0,f0],dense_output=True,rtol=1e-11,atol=1e-13); return s.sol

class March:
    def __init__(s,N=70,ymax=40.0,a=4.0):
        D1,x=cheb(N); b=1+2*a/ymax; s.y=a*(1+x)/(b-x); yx=a*(b+1)/(b-x)**2; s.D=np.diag(1/yx)@D1; s.N=N; s.nb=N+1
        s.D2=s.D@s.D; s.sol=blasius()
    frozen=False
    fsm=None      # Falkner-Skan exponent (Ue ~ x^m) ; None = original Blasius branch
    rot=0.0       # frame rotation Omega_z*L/U about the spanwise axis (Coriolis)
    def base(s,xi,Re0):
        if s.frozen:
            U,Uy,V,Vy,Ux,Vx=s.base_(1.0,Re0); z=0*U; return U,Uy,z,z,z,z
        return s.base_(xi,Re0)
    def base_fs(s,xi,Re0):
        from .bl import fs_profile
        m_=s.fsm
        if getattr(s,'_fs',None) is None or s._fs[0]!=m_: s._fs=(m_,fs_profile(m_,emax=40.0).sol)
        sol=s._fs[1];c=np.sqrt((m_+1)/2)
        def at(x_):
            eta=np.minimum(c*s.y*x_**((m_-1)/2),39.9);f,fp,fpp=sol(eta)
            U=x_**m_*fp;V=-(x_**((m_-1)/2)/(c*Re0))*((m_+1)/2*f+(m_-1)/2*eta*fp);return U,V
        U,V=at(xi);h=1e-4*xi;Up,Vp=at(xi+h);Um,Vm=at(xi-h)
        Uy=s.D@U;Vy=s.D@V;Ux=(Up-Um)/(2*h)/Re0;Vx=(Vp-Vm)/(2*h)/Re0
        return U,Uy,V,Vy,Ux,Vx
    def base_(s,xi,Re0):
        if s.fsm is not None: return s.base_fs(xi,Re0)
        eta=np.minimum(s.y/np.sqrt(xi),39.9); f,fp,fpp=s.sol(eta)
        U=fp; Uy=fpp/np.sqrt(xi); V=(eta*fp-f)/(2*Re0*np.sqrt(xi)); 
        Ux=(1/Re0)*fpp*(-eta/(2*xi))
        h=1e-4*xi; 
        def Vat(x_): e=np.minimum(s.y/np.sqrt(x_),39.9); F,Fp,_=s.sol(e); return (e*Fp-F)/(2*Re0*np.sqrt(x_))
        Vx=(Vat(xi+h)-Vat(xi-h))/(2*h)/Re0; Vy=s.D@V
        return U,Uy,V,Vy,Ux,Vx
    def ops(s,xi,Re0,lam,kap_unit=True):
        """returns (A0, K, Bx) with  Bx dq/dx_L + A0 q + kap*K q = 0   (q=[u,v,w,p])"""
        n=s.nb;I=np.eye(n);Z=np.zeros((n,n));D=s.D;D2=s.D2;U,Uy,V,Vy,Ux,Vx=s.base(xi,Re0);Re=Re0;il=1j*lam
        Lv=(D2-lam**2*I)/Re; dU=np.diag(U); dV=np.diag(V)
        A0=np.block([[np.diag(Ux)+dV@D-Lv, np.diag(Uy), Z, Z],
                     [np.diag(Vx), dV@D+np.diag(Vy)-Lv, Z, D],
                     [Z, Z, dV@D-Lv, il*I],
                     [Z, D, il*I, Z]]).astype(complex)
        A0[:n,n:2*n]=np.diag(Uy-2*s.rot); A0[n:2*n,:n]+=2*s.rot*I
        K=np.zeros((4*n,4*n),complex); K[n:2*n,:n]=-2*dU
        Bx=np.zeros((4*n,4*n),complex); Bx[:n,:n]=dU;Bx[n:2*n,n:2*n]=dU;Bx[2*n:3*n,2*n:3*n]=dU;Bx[3*n:,:n]=I
        return A0,K,Bx
    def bc(s,M,rhs=None):
        n=s.nb;N=s.N
        for k in range(3):
            for r in (k*n,k*n+N): M[r]=0;M[r,r]=1
        return M
    def neutral_parallel(s,lam,Re0=1.0):
        """spatial/stationary neutral curvature of the FROZEN parallel profile at xi=1 (no V, no x-derivatives): A00 q = -kap K q; returns G^2=-kap*Re^2"""
        n=s.nb;N=s.N;A0,K,Bx=s.ops(1.0,Re0,lam)
        U,Uy,V,Vy,Ux,Vx=s.base(1.0,Re0); 
        I=np.eye(n);Z=np.zeros((n,n));D=s.D;Lv=(s.D2-lam**2*I)/Re0;il=1j*lam
        P=np.block([[-Lv,np.diag(Uy-2*s.rot),Z,Z],[2*s.rot*I,-Lv,Z,D],[Z,Z,-Lv,il*I],[Z,D,il*I,Z]]).astype(complex)
        Kk=K.copy()
        for k in range(3):
            for r in (k*n,k*n+N): P[r]=0;P[r,r]=1;Kk[r]=0
        w=sl.eig(P,-Kk,right=False); w=w[np.isfinite(w)&(abs(w)<1e9)]
        w=w[(abs(w.imag)<1e-6*abs(w))&(w.real<0)]   # kap<0 concave
        return (-w.real*Re0**2).min() if len(w) else np.nan

def march(m, Re0, lam, kap, xi0, xi1, dxi, q0=None, seed=None, every=20):
    """march from xi0 to xi1; kap = -L/R (constant, L at x=x0 units). returns xis, energy E(xi)=int(|u|^2+|v|^2+|w|^2)dy, umax, final q"""
    n=m.nb;N=m.N;y=m.y
    if q0 is None:
        q0=np.zeros(4*n,complex); q0[:n]=(y*np.exp(-(y/3.0)**2)); q0[:n][[0,N]]=0
    q=q0.copy(); xis=[xi0]; E=[];um=[]
    def meas(q): u,v,w=q[:n],q[n:2*n,],q[2*n:3*n]; return np.trapezoid((abs(u)**2+abs(v)**2+abs(w)**2)[::-1],y[::-1]),abs(u).max()
    e,um0=meas(q);E.append(e);um.append(um0);xi=xi0;k=0
    while xi<xi1-1e-12:
        xin=xi+dxi;dx=Re0*dxi;xm=xin
        A0,K,Bx=m.ops(xm,Re0,lam);M=Bx/dx+A0+kap*K;rhs=(Bx/dx)@q
        for kk in range(3):
            for r in (kk*n,kk*n+N): M[r]=0;M[r,r]=1;rhs[r]=0
        q=np.linalg.solve(M,rhs);xi=xin;k+=1
        if k%every==0 or xi>=xi1-1e-12:
            e,u_=meas(q);xis.append(xi);E.append(e);um.append(u_)
    return np.array(xis),np.array(E),np.array(um),q

def local_gamma(m,Re0,lam,kap,xi):
    """most unstable spatial growth rate gamma (per x_L) of the frozen profile+curvature at station xi: (A0+kap K) q + gamma Bx q = 0 (keeps V,Ux terms off: parallel)"""
    n=m.nb;N=m.N
    A0,K,Bx=m.ops(xi,Re0,lam)
    U,Uy,V,Vy,Ux,Vx=m.base(xi,Re0);I=np.eye(n);Z=np.zeros((n,n));D=m.D;Lv=(m.D2-lam**2*I)/Re0;il=1j*lam
    P=np.block([[-Lv,np.diag(Uy-2*m.rot),Z,Z],[2*m.rot*I,-Lv,Z,D],[Z,Z,-Lv,il*I],[Z,D,il*I,Z]]).astype(complex)+kap*K
    for k in range(3):
        for r in (k*n,k*n+N): P[r]=0;P[r,r]=1;Bx[r]=0
    w=sl.eig(P,-Bx,right=False);w=w[np.isfinite(w)&(abs(w)<5)]
    return w[np.argmax(w.real)] if len(w) else np.nan

def modal_projection(m,Re0,lam,kap,xis,dxi=0.02):
    """Projected (single-mode, PSE-type) amplitude equation  a'/a = gamma + delta, q = a(x) phi(x) :
       delta = -[ l^H Bx phi_x + l^H dM phi ]/(l^H Bx phi),  dM = (full non-parallel operator) - (parallel operator),
       l = LEFT eigenvector of the local parallel problem (P+gamma Bx) phi=0, phi_x by centred differences of the phase-aligned, unit-norm eigenvector.
       returns gamma_loc, delta (per x_L) at xis.  Gauge: phi normalised to unit 2-norm and phase-aligned (<phi_prev,phi> real) -> int phi^H phi_x = 0."""
    n=m.nb;N=m.N;I=np.eye(n);Z=np.zeros((n,n));D=m.D;il=1j*lam
    def parts(xi):
        A0,K,Bx=m.ops(xi,Re0,lam);Lv=(m.D2-lam**2*I)/Re0
        U,Uy,V,Vy,Ux,Vx=m.base(xi,Re0)
        P=np.block([[-Lv,np.diag(Uy-2*m.rot),Z,Z],[2*m.rot*I,-Lv,Z,D],[Z,Z,-Lv,il*I],[Z,D,il*I,Z]]).astype(complex)+kap*K
        dM=(A0+kap*K)-P
        for k in range(3):
            for r in (k*n,k*n+N): P[r]=0;P[r,r]=1;Bx[r]=0;dM[r]=0
        return P,Bx,dM
    def mode(xi,guess=None):
        P,Bx,dM=parts(xi)
        w,vl,vr=sl.eig(P,-Bx,left=True,right=True)
        ok=np.isfinite(w)&(abs(w)<5)
        idx=np.where(ok)[0]
        if guess is None: j=idx[np.argmax(w[idx].real)]
        else: j=idx[np.argmin(abs(w[idx]-guess))]
        return w[j],vr[:,j],vl[:,j],Bx,dM
    out=[];g=None;prev=None
    for xi in xis:
        h=dxi*xi
        wm,pm,_,_,_=mode(xi-h,g);wc,pc,lc,Bx,dM=mode(xi,wm);wp,pp,_,_,_=mode(xi+h,wc);g=wc
        def norm(v,ref):
            v=v/np.linalg.norm(v);ph=np.vdot(ref,v);return v*np.conj(ph)/abs(ph)
        pc=pc/np.linalg.norm(pc);pm=norm(pm,pc);pp=norm(pp,pc)
        phx=(pp-pm)/(2*h*Re0)
        den=np.vdot(lc,Bx@pc);dlt=-(np.vdot(lc,Bx@phx)+np.vdot(lc,dM@pc))/den
        u_,v_,w_=pc[:n],pc[n:2*n],pc[2*n:3*n];Em=np.trapezoid((abs(u_)**2+abs(v_)**2+abs(w_)**2)[::-1],m.y[::-1])
        out.append((xi,wc,dlt,np.sqrt(Em)))
    return out

def march_nl(m, Re0, lam, kap, xi0, xi1, dxi, A0, nm=3, nz=12, q0=None, every=20, fixed_ic=None, channel='full'):
    """Nonlinear steady boundary-region march with spanwise Fourier modes 0..nm (fundamental wavenumber lam).
    field(y,theta) = q_0 + sum_{m>=1} Re[q_m e^{i m theta}], theta = lam z (u,v,p cos-type, w sin-type).  Linear parts implicit (backward Euler),
    nonlinear terms (u u_x + v u_y + w u_z etc. + centrifugal -kap u^2) explicit with x-derivative from the previous step.
    returns xis, A1 (= max|u_1|), mean-distortion max|u_0|, harmonic max|u_2|, final state list."""
    n=m.nb;N=m.N;y=m.y;D=m.D;th=2*np.pi*np.arange(nz)/nz
    # initial: linear vortex-type IC on mode 1, scaled to max|u1| = A0 after a short linear pre-march (so u is consistent)
    Q=[np.zeros(4*n,complex) for _ in range(nm+1)]
    if q0 is None:
        v=y**2*np.exp(-(y/2.5)**2);q=np.zeros(4*n,complex);q[n:2*n]=v;q[2*n:3*n]=-(D@v)/(1j*lam)
    else: q=q0.copy()
    for k in range(3):
        for r in (k*n,k*n+N): q[r]=0
    Q[1]=q*(A0/max(abs(q[:n]).max(),abs(q[n:2*n]).max()))
    Qprev=[x.copy() for x in Q];xi=xi0;xis=[xi];A1=[abs(Q[1][:n]).max()];U0=[0.0];U2=[0.0]
    # mode-0 system fixed-structure rows
    def build(xi_,mm):
        lm=mm*lam;A0_,K,Bx=m.ops(xi_,Re0,lm) if mm>0 else m.ops(xi_,Re0,1e-30);M=A0_+kap*K
        if mm==0:
            M[2*n:3*n]=0;Bx[2*n:3*n]=0
            for r in range(2*n,3*n): M[r,r]=1
            M[3*n]=0;Bx[3*n]=0;M[3*n,3*n+0]=1       # replace continuity at top node by p0(top)=0
        for k in range(3):
            if mm==0 and k==2: continue
            rows=(k*n+N,) if (mm==0 and k==1) else (k*n,k*n+N)   # mean mode: v free at the top (entrainment)
            for r in rows: M[r]=0;M[r,r]=1;Bx[r]=0
        return M,Bx
    def phys(Qs,fn):   # field values at theta_j for component slice
        f=np.zeros((nz,n))
        f+=fn(Qs[0]).real
        for mm in range(1,nm+1): f+=np.real(np.outer(np.exp(1j*mm*th),fn(Qs[mm])))
        return f
    comp=lambda c:(lambda q:q[c*n:(c+1)*n])
    def proj(F):  # F (nz,n) -> modes 0..nm complex amplitude
        out=[F.mean(0).astype(complex)]
        for mm in range(1,nm+1): out.append(2*np.einsum('j,jy->y',np.exp(-1j*mm*th),F)/nz)
        return out
    k=0
    while xi<xi1-1e-12:
        xin=xi+dxi;dx=Re0*dxi
        dQ=[(Q[mm]-Qprev[mm])/dx if k>0 else 0*Q[mm] for mm in range(nm+1)]
        u=phys(Q,comp(0));v=phys(Q,comp(1));w=np.zeros((nz,n))
        for mm in range(1,nm+1): w+=np.real(np.outer(np.exp(1j*mm*th),Q[mm][2*n:3*n]))
        def der_y(F): return F@D.T
        def der_z(Qs,c): 
            f=np.zeros((nz,n))
            for mm in range(1,nm+1): f+=np.real(np.outer(1j*mm*lam*np.exp(1j*mm*th),Qs[mm][c*n:(c+1)*n]))
            return f
        ux=phys(dQ,comp(0));vx=phys(dQ,comp(1));wx=np.zeros((nz,n))
        for mm in range(1,nm+1): wx+=np.real(np.outer(np.exp(1j*mm*th),dQ[mm][2*n:3*n]))
        uy,vy,wy=der_y(u),der_y(v),der_y(w);uz,vz,wz=der_z(Q,0),der_z(Q,1),der_z(Q,2)
        Nu=u*ux+v*uy+w*uz; Nv=u*vx+v*vy+w*vz-kap*u*u; Nw=u*wx+v*wy+w*wz
        Nh=[proj(Nu),proj(Nv),proj(Nw)]
        Qn=[]
        for mm in range(nm+1):
            M,Bx=build(xin,mm);M=M+Bx/dx;rhs=(Bx/dx)@Q[mm]
            rhs[:n]-=Nh[0][mm];rhs[n:2*n]-=Nh[1][mm];rhs[2*n:3*n]-=Nh[2][mm]
            for kk in range(3):
                if mm==0 and kk==2: continue
                for r in ((kk*n+N,) if (mm==0 and kk==1) else (kk*n,kk*n+N)): rhs[r]=0
            if mm==0: rhs[3*n]=0; rhs[2*n:3*n]=0
            Qn.append(np.linalg.solve(M,rhs))
        if channel=='mean':          # fundamental + mean-flow (spanwise-uniform) channel only (the C2 channel): harmonics suppressed
            for mm in range(2,nm+1): Qn[mm]=0*Qn[mm]
        elif channel=='harm':        # fundamental + harmonics, mean-flow distortion frozen at zero
            Qn[0]=0*Qn[0]
        Qprev=Q;Q=Qn;xi=xin;k+=1
        if k%every==0 or xi>=xi1-1e-12:
            xis.append(xi);A1.append(abs(Q[1][:n]).max());U0.append(abs(Q[0][:n]).max());U2.append(abs(Q[2][:n]).max() if nm>=2 else 0)
    return np.array(xis),np.array(A1),np.array(U0),np.array(U2),Q
