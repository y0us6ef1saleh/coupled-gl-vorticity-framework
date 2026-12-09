import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
class Red:
    def __init__(s,Re,dyn,sl,N=64,Nx=12,dt=0.05,reb=25):
        s.dyn=dyn;s.sl=sl;s.ts=TS(Re,dyn+sl,N,Nx,dt);s.N=N;s.Re=Re;s.reb=reb;s.J=None;s.Om=-0.18;s.NB=N+1
        s.eslots=[m for m in sl if m[1]>0]
    def pack_idx(s):
        return [(m,'v') for m in s.sl]+[(m,'e') for m in s.eslots]
    def getx(s,V,E):
        return np.concatenate([(V[m] if f=='v' else E[m]) for m,f in s.pack_idx()])
    def setx(s,V,E,x):
        NB=s.NB;i=0
        for m,f in s.pack_idx():
            (V if f=='v' else E)[m]=x[i*NB:(i+1)*NB].copy();i+=1
    def resid(s,U,V,E,Om):
        ts=s.ts;nlv,h0=ts.nl(U,V,E);out=[]
        for m in s.sl:
            n=m[0];Ai,B,Aei,Be,k2,L=ts.M[m];v=V[m]
            out.append(((L@L)@v)/s.Re-1j*n*Om*(L@v)+nlv[m][0])
        for m in s.eslots:
            n=m[0];Ai,B,Aei,Be,k2,L=ts.M[m];e=E[m]
            out.append((L@E[m])/s.Re-1j*n*Om*e+nlv[m][1])
        return np.concatenate(out)
    def bcrows(s):
        NB=s.NB;N=s.N;rows=[];i=0
        for m,f in s.pack_idx():
            o=i*NB;i+=1
            rows.append((o+0,o+0,None));rows.append((o+N,o+N,None))
            if f=='v': rows.append((o+1,o,'D0'));rows.append((o+N-1,o,'DN'))
        return rows
    def solve_slaved(s,U,V,E,rebuild):
        NB=s.NB;N=s.N;Om=s.Om
        for m in s.sl: V[m]=np.zeros(NB,complex)
        for m in s.eslots: E[m]=np.zeros(NB,complex)
        S=s.resid(U,V,E,Om);n=len(S)
        if rebuild or s.J is None:
            J=np.zeros((2*n,2*n))
            for j in range(n):
                for k,ph in enumerate((1.0,1j)):
                    x=np.zeros(n,complex);x[j]=ph;s.setx(V,E,x);r=s.resid(U,V,E,Om)-S
                    J[:n,k*n+j]=r.real;J[n:,k*n+j]=r.imag
            s.J=J
        J=s.J.copy();rhs=-np.concatenate([S.real,S.imag])
        D=s.ts.D
        for (row,o,kind) in s.bcrows():
            for part in (0,1):
                r=row+part*n;J[r,:]=0;rhs[r]=0
                if kind is None: J[r,o+part*n]=1
                else:
                    idx=0 if kind=='D0' else N
                    J[r,part*n+o:part*n+o+s.NB]=D[idx]
        sol=np.linalg.solve(J,rhs);x=sol[:n]+1j*sol[n:];s.setx(V,E,x);return x
    def omega(s,U,V,E):
        ts=s.ts;nlv,h0=ts.nl(U,V,E);m=(1,1);Ai,B,Aei,Be,k2,L=ts.M[m]
        r=(L@L)@V[m]/s.Re+nlv[m][0];Mx=L.astype(complex).copy();r=r.copy();r[[0,1,s.N-1,s.N]]=0
        Mx[0]=0;Mx[0,0]=1;Mx[s.N]=0;Mx[s.N,s.N]=1;Mx[1]=0;Mx[1]=ts.D[0];Mx[s.N-1]=ts.D[s.N]
        dv=np.linalg.solve(Mx,r);v=V[m];g=np.sum(ts.w*np.conj(v)*dv)/np.sum(ts.w*abs(v)**2);return g.imag
    def run(s,a0,T,out=10):
        ts=s.ts;U,V,E,c=ts.init(a0);prev=None;rec=[];dt=ts.dt;nst=int(T/dt);s.Om=-ts.sol.al*0-0.18
        # initial Om from linear OS: omega = alpha*c
        s.Om=AL3*c.real
        for k in range(nst):
            if s.sl: s.solve_slaved(U,V,E,rebuild=(k%s.reb==0))
            if k%10==0 and s.sl:
                try: s.Om=s.omega(U,V,E)
                except Exception: pass
            # step dyn modes only
            nlv,h0=ts.nl(U,V,E)
            if prev is None: prev=(nlv,h0)
            for (n,m) in s.dyn:
                Ai,B,Aei,Be,k2,L=ts.M[(n,m)];a,b=nlv[(n,m)];pa,pb=prev[0][(n,m)]
                r=B@V[(n,m)]+dt*(1.5*a-0.5*pa);r[[0,1,s.N-1,s.N]]=0;V[(n,m)]=Ai@r
                if m>0:
                    r=Be@E[(n,m)]+dt*(1.5*b-0.5*pb);r[[0,s.N]]=0;E[(n,m)]=Aei@r
                if n==0: V[(n,m)]=V[(n,m)].real+0j;E[(n,m)]=1j*E[(n,m)].imag
            r=ts.Bu@U+dt*(1.5*h0-0.5*prev[1]);r[0]=0;r[s.N]=0;Ua=ts.Mui@r;G=(4/3-ts.w@Ua)/(ts.w@ts.Ubv);U=Ua+G*ts.Ubv
            prev=(nlv,h0)
            if (k+1)%int(out/dt)==0:
                rec.append(((k+1)*dt,U.copy(),{kk:v.copy() for kk,v in V.items()},{kk:v.copy() for kk,v in E.items()}))
                if not np.isfinite(U).all() or np.abs(U-(1-ts.sol.y**2)).max()>0.6: break
        return rec
def compare(rec,ref,ys):
    out=[]
    for (t,U,V,E),(t2,U2,V2,E2) in zip(rec,ref):
        out.append((t,abs(V[(1,1)][ys]),abs(V2[(1,1)][ys]),abs(V[(0,2)][ys]),abs(V2[(0,2)][ys]),np.sqrt(np.sum(ts_w*(U-U2)**2))/np.sqrt(np.sum(ts_w*(U2-(1-Y**2))**2)+1e-30)))
    return out
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);variant=sys.argv[4];reb=int(sys.argv[5]) if len(sys.argv)>5 else 25
    SL={'G':[(1,3),(1,5)],'H':[(1,3)],'F':[(1,3)],'D':[(1,3),(2,2),(3,1),(3,3)],'A':[(1,3)],'B':[(1,3),(3,1),(3,3),(2,0),(2,2)],'C':[]}[variant]
    DYN=[(1,1),(0,2)]+([(2,0)] if variant=='D' else [])+([(0,4)] if variant=='F' else [])+([(0,4),(0,6),(0,8)] if variant in 'GH' else [])
    R=Red(Re,DYN,SL,Nx=(26 if variant in 'GH' else (16 if variant=='F' else 12)),reb=reb);t0=time.time();rec=R.run(a0,T)
    pickle.dump(rec,open('red3d_%s_%d_%g.pkl'%(variant,Re,a0),'wb'));print("saved",variant,len(rec),"%.0fs"%(time.time()-t0))
