import numpy as np,os
from pp import cheb, os_eig
class P3:
    def __init__(s,al,be,modes,N=32,freeze=False,Nx=12):
        s.al=al;s.be=be;s.theta=np.arctan2(be,al);s.Rce=5772.22/np.cos(s.theta);s.N=N;s.freeze=freeze;s.Nx=Nx;s.Nz=int(os.environ.get('NZ',Nx))
        s.D,s.y=cheb(N);s.D2=s.D@s.D;s.D4=s.D2@s.D2;s.I=np.eye(N+1)
        s.modes=sorted(set(modes))     # (n,m), n>=0, m>=0 ; (0,0) included implicitly as mean
        s.modes=[m for m in s.modes if m!=(0,0)]
        w=np.ones(N+1);th=np.pi*np.arange(N+1)/N
        # Clenshaw-Curtis weights
        v=np.ones(N-1);w=np.zeros(N+1)
        if N%2==0:
            w[0]=w[N]=1/(N**2-1)
            for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
            v-=np.cos(N*th[1:-1])/(N**2-1)
        w[1:-1]=2*v/N;s.w=w
        s.ystar=np.argmin(abs(s.y-0.5))
        # layout
        s.lay=[];off=0;nb=N+1
        if not freeze: s.lay.append(('U',None,off));off+=nb
        for (n,m) in s.modes:
            if n==0: s.lay.append(('v0',(n,m),off));off+=nb;s.lay.append(('e0',(n,m),off));off+=nb
            elif m==0: s.lay.append(('vc',(n,m),off));off+=2*nb
            else: s.lay.append(('vc',(n,m),off));off+=2*nb;s.lay.append(('ec',(n,m),off));off+=2*nb
        s.off_x=off  # G (if not freeze), c, q
        s.nun=off+(0 if freeze else 1)+2
    def unpack(s,z):
        nb=s.N+1;V={};E={};U=None
        for kind,mm,o in s.lay:
            if kind=='U': U=z[o:o+nb]
            elif kind=='v0': V[mm]=z[o:o+nb]+0j
            elif kind=='e0': E[mm]=1j*z[o:o+nb]
            elif kind=='vc': V[mm]=z[o:o+nb]+1j*z[o+nb:o+2*nb]
            elif kind=='ec': E[mm]=z[o:o+nb]+1j*z[o+nb:o+2*nb]
        k=s.off_x
        if not s.freeze: G=z[k];k+=1
        else: G=None
        return U,V,E,G,z[k],s.Rce*(1+z[k+1])
    def modeset(s,V,E):
        # all (n,m) with n>=0, m in +-; returns dict (n,m)->(kx,kz,v,e)
        al,be=s.al,s.be;out={}
        for (n,m),v in V.items():
            e=E.get((n,m),np.zeros_like(v))
            out[(n,m)]=(n*al,m*be,v,e)
            if m!=0: out[(n,-m)]=(n*al,-m*be,v,-e)
        return out
    def fields(s,U,ms):
        N=s.N;Nx=s.Nx;Nz=s.Nz;nb=N+1;D=s.D
        keys=['u','v','w','ox','oy','oz']
        G={k:np.zeros((Nx,Nz,nb),complex) for k in keys}
        def put(k,n,m,val):
            G[k][n%Nx,m%Nz]+=val
            if not(n==0 and m==0): G[k][(-n)%Nx,(-m)%Nz]+=np.conj(val)
        for (n,m),(kx,kz,v,e) in ms.items():
            k2=kx*kx+kz*kz;Dv=D@v
            u=1j/k2*(kx*Dv-kz*e); w=1j/k2*(kz*Dv+kx*e)
            ox=D@w-1j*kz*v; oz=1j*kx*v-D@u; oy=e
            if n==0 and m<0: continue   # added via conj of (0,-m)
            for k,val in zip(keys,(u,v,w,ox,oy,oz)): put(k,n,m,val)
        if U is not None:
            G['u'][0,0]+=U; G['oz'][0,0]+=-(D@U)
        F={k:np.fft.ifft2(G[k],axes=(0,1)).real*Nx*Nz for k in keys}
        return F
    def residual_core(s,U,ms,c,Re,Gp):
        Nx=s.Nx;Nz=s.Nz;D=s.D
        F=s.fields(U,ms)
        hx=F['v']*F['oz']-F['w']*F['oy'];hy=F['w']*F['ox']-F['u']*F['oz'];hz=F['u']*F['oy']-F['v']*F['ox']
        H=[np.fft.fft2(h,axes=(0,1))/(Nx*Nz) for h in (hx,hy,hz)]
        return H
    def res(s,z,a,theta=None):
        N=s.N;nb=N+1;D=s.D;D2=s.D2;D4=s.D4
        U,V,E,Gp,c,Re=s.unpack(z)
        if s.freeze: U=1-s.y**2; Gp=2/Re
        ms=s.modeset(V,E)
        H=s.residual_core(U,ms,c,Re,Gp);Nx=s.Nx
        out=[]
        parts={}
        for (n,m),(kx,kz,v,e) in ms.items():
            if m<0 or (n==0 and m<=0): continue
            hx,hy,hz=[Hh[n%Nx,m%s.Nz] for Hh in H]
            k2=kx*kx+kz*kz
            L=D2-k2*s.I
            rv=-1j*kx*c*(L@v)-(-k2*hy-D@(1j*kx*hx+1j*kz*hz)+(L@(L@v))/Re)
            re=-1j*kx*c*e-(1j*kz*hx-1j*kx*hz+(L@e)/Re)
            rv=rv.copy();re=re.copy()
            rv[0]=v[0];rv[N]=v[N];rv[1]=(D@v)[0];rv[N-1]=(D@v)[N]
            re[0]=e[0];re[N]=e[N]
            parts[(n,m)]=(rv,re)
        if not s.freeze:
            h0=H[0][0,0].real
            rU=(D2@U)/Re+h0+Gp; rU[0]=U[0];rU[N]=U[N]
            out.append(rU)
        for kind,mm,o in s.lay:
            if kind=='v0': out.append(parts[mm][0].real)
            elif kind=='e0': out.append(parts[mm][1].imag)
            elif kind=='vc': r=parts[mm][0];out+= [r.real,r.imag]
            elif kind=='ec': r=parts[mm][1];out+= [r.real,r.imag]
        if not s.freeze: out.append([np.dot(s.w,U)-4/3])
        out.append([V[(1,1)][s.ystar].real-a if (1,1) in V else V[(1,0)][s.ystar].real-a]); out.append([ (V[(1,1)] if (1,1) in V else V[(1,0)])[s.ystar].imag])
        return np.concatenate([np.atleast_1d(x) for x in out])
def newton(sol,z,a,it=40,tol=1e-9):
    for k in range(it):
        r=sol.res(z,a);nr=np.linalg.norm(r)
        if nr<tol: break
        J=np.empty((len(r),len(z)))
        for j in range(len(z)):
            zz=z.copy();h=1e-7*max(1,abs(z[j]));zz[j]+=h;J[:,j]=(sol.res(zz,a)-r)/h
        z=z+np.linalg.lstsq(J,-r,rcond=None)[0]
    return z,nr

def init(sol,a):
    th=sol.theta;k=np.hypot(sol.al,sol.be)
    c,v,_,_=os_eig(sol.Rce*np.cos(th),k,sol.N)
    v=v/v[sol.ystar]*a
    parts=[]
    nb=sol.N+1
    z=np.zeros(sol.nun)
    for kind,mm,o in sol.lay:
        if kind=='U': z[o:o+nb]=1-sol.y**2
        if kind=='vc' and mm==(1,1) or (kind=='vc' and mm==(1,0) and (1,1) not in sol.modes):
            if mm[0]==1: z[o:o+nb]=v.real;z[o+nb:o+2*nb]=v.imag
    k0=sol.off_x
    if not sol.freeze: z[k0]=2/sol.Rce;k0+=1
    z[k0]=c.real;z[k0+1]=0.0
    return z
def curve(al,be,modes,freeze,As,N=32,Nx=12):
    sol=P3(al,be,modes,N,freeze,Nx);z=init(sol,As[0]);out=[]
    for a in As:
        z,nr=newton(sol,z,a);out.append((a,sol.unpack(z)[5]-sol.Rce,nr))
    return out

def newton2(sol,z,a,it=12,tol=1e-9):
    J=None;prev=1e9
    for k in range(it):
        r=sol.res(z,a);nr=np.linalg.norm(r)
        if nr<tol: break
        if J is None or nr>0.3*prev:
            J=np.empty((len(r),len(z)))
            for j in range(len(z)):
                zz=z.copy();h=1e-7*max(1,abs(z[j]));zz[j]+=h;J[:,j]=(sol.res(zz,a)-r)/h
            lu=None
        prev=nr
        z=z+np.linalg.lstsq(J,-r,rcond=None)[0]
    return z,nr
def curve2(al,be,modes,freeze,As,N=48,Nx=8):
    sol=P3(al,be,modes,N,freeze,Nx);z=init(sol,As[0]);out=[]
    for a in As:
        z,nr=newton2(sol,z,a);out.append((a,sol.unpack(z)[5]-sol.Rce,nr));print("   a",a,out[-1][1],nr,flush=True)
    return out,sol,z

def eta_fix(sol,z,a):
    nb=sol.N+1
    cols=[]
    for kd,mm,o in sol.lay:
        if kd=='ec': cols+=list(range(o,o+2*nb))
        if kd=='e0': cols+=list(range(o,o+nb))
    cols=np.array(cols)
    for _ in range(3):
        r=sol.res(z,a)
        J=np.empty((len(r),len(cols)))
        for i,j in enumerate(cols):
            zz=z.copy();h=1e-7*max(1,abs(z[j]));zz[j]+=h;J[:,i]=(sol.res(zz,a)-r)/h
        z=z.copy();z[cols]+=np.linalg.lstsq(J,-r,rcond=None)[0]
    return z
