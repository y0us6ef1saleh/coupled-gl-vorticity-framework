from phys3run import *
def slave(P,Re,Om,n):
    U=np.real(D@P[0]);Upp=D2@U;Ln=Lm(n);P0=P.copy();P0[n]=0;S=Jterm(P0)[n]
    Lam=1j*n*AL*(np.diag(U)@Ln-np.diag(Upp));Mx=((Ln@Ln)/Re-Lam-1j*n*Om*Ln).astype(complex);r=S.copy();bcfix(Mx,r);return np.linalg.solve(Mx,r)
def run2(Re,a0,T=3500,dt=0.05,out=10,nit=3):
    P=np.zeros((4,N+1),complex);P[0]=y-y**3/3;c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=None;rec=[];t=0
    for s in range(int(T/dt)):
        if not np.isfinite(P).all() or np.abs(P[1]).max()>1: rec.append((t,float('inf'),np.zeros(N+1)));break
        Om,_=omega(P,Re)
        for _ in range(nit): P[2]=slave(P,Re,Om,2);P[3]=slave(P,Re,Om,3)
        J=Jterm(P);Jx=1.5*J-0.5*Jp if Jp is not None else J
        for n in range(2):
            r=Bm[n]@P[n]-dt*Jx[n];r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0;P[n]=Ainv[n]@r
        Jp=J;t+=dt
        if s%int(out/dt)==0: rec.append((t,EN(P[1]),np.real(D@P[0]).copy()))
    return rec
if __name__=="__main__":
    k=(float(sys.argv[1]),float(sys.argv[2]));t0=time.time();rc=run2(*k);ref=C.RAW[k]
    print(k,"%.0fs"%(time.time()-t0)," M=1 + slaved psi2,psi3: t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref)," A_final %.4f ref %.4f"%(rc[-1][1],ref[-1][4]))
