import sys,pickle,time,numpy as np,warnings;warnings.filterwarnings("ignore")
from scipy.linalg import lu_factor,lu_solve
from red3d import *
class RedK(Red):
    lu=None
    def solve_slaved(s,U,V,E,rebuild):
        NB=s.NB;N=s.N;Om=s.Om
        for m in s.sl: V[m]=np.zeros(NB,complex)
        for m in s.eslots: E[m]=np.zeros(NB,complex)
        S=s.resid(U,V,E,Om);n=len(S)
        if rebuild or s.lu is None:
            J=np.zeros((2*n,2*n))
            for j in range(n):
                for k,ph in enumerate((1.0,1j)):
                    x=np.zeros(n,complex);x[j]=ph;s.setx(V,E,x);r=s.resid(U,V,E,Om)-S
                    J[:n,k*n+j]=r.real;J[n:,k*n+j]=r.imag
            D=s.ts.D;s.bc=[]
            for (row,o,kind) in s.bcrows():
                for part in (0,1):
                    r=row+part*n;J[r,:]=0;s.bc.append(r)
                    if kind is None: J[r,o+part*n]=1
                    else:
                        idx=0 if kind=='D0' else N
                        J[r,part*n+o:part*n+o+s.NB]=D[idx]
            s.rs=1.0/np.maximum(abs(J).max(axis=1),1e-300);J=J*s.rs[:,None];s.Jfull=J;s.lu=lu_factor(J)
        rhs=-np.concatenate([S.real,S.imag]);rhs[s.bc]=0;rhs=rhs*s.rs
        sol=lu_solve(s.lu,rhs);x=sol[:n]+1j*sol[n:];s.setx(V,E,x);return x
VAR={'M5':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7),(2,0)],[(2,2),(2,4),(2,6),(2,8)]),'M4':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7),(2,0)],[(2,2),(2,4)]),'M3':([(1,1),(0,2),(0,4),(0,6),(0,8),(0,10),(0,12),(1,3),(1,5),(1,7),(1,9),(1,11)],[(2,0),(2,2),(2,4)]),'N0':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7)],[]),'K2':([(1,1),(0,2),(0,4),(0,6),(0,8)],[(1,3),(1,5),(1,7),(2,0),(2,2),(2,4)]),
     'M2':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7)],[(2,0),(2,2),(2,4)]),
     'N2':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7),(2,0),(2,2),(2,4)],[]),
     'L2':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7),(2,0),(2,2),(2,4)][:5]+[(1,3),(1,5),(1,7)][:0],[]),'K':([(1,1),(0,2),(0,4),(0,6),(0,8)],[(1,3),(1,5),(1,7),(2,0),(2,2),(2,4),(2,6),(2,8)]),
     'L':([(1,1),(0,2),(0,4),(0,6),(0,8)],[(1,3),(1,5),(1,7)]),
     'M':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7)],[(2,0),(2,2),(2,4),(2,6),(2,8)]),
     'N':([(1,1),(0,2),(0,4),(0,6),(0,8),(1,3),(1,5),(1,7),(2,0),(2,2),(2,4),(2,6),(2,8)],[])}
def run2(s,a0,T,out=10,verbose=False):
    ts=s.ts;U,V,E,c=ts.init(a0);prev=None;rec=[];dt=ts.dt;nst=int(T/dt)
    s.Om=s.omega(U,V,E)
    for k in range(nst):
        try:
            if s.sl: s.solve_slaved(U,V,E,rebuild=(k%s.reb==0))
        except ValueError:
            print('FAIL at t=%.1f'%(k*dt),flush=True);break
        if k%10==0 and s.sl:
            try: s.Om=s.omega(U,V,E)
            except Exception: pass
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
        if verbose and k%100==0: print(k,"Om %.4f |v11| %.3e"%(s.Om,abs(V[(1,1)][ts.ys]))+" slaved:"+" ".join("%s %.1e"%(m,abs(V[m][ts.ys])) for m in s.sl[:5]),flush=True)
        if (k+1)%int(out/dt)==0:
            rec.append(((k+1)*dt,U.copy(),{kk:v.copy() for kk,v in V.items()},{kk:v.copy() for kk,v in E.items()}))
            import os
            if os.environ.get('PART') and len(rec)%10==0: pickle.dump(rec,open(os.environ['PART'],'wb'))
            if not np.isfinite(U).all() or np.abs(U-(1-ts.sol.y**2)).max()>0.6: break
    return rec
RedK.run=run2
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3]);v=sys.argv[4];reb=int(sys.argv[5]);tag=sys.argv[6]
    dyn,sl=VAR[v];R=RedK(Re,dyn,sl,64,8,0.05,reb);t0=time.time();rec=R.run(a0,T,10,len(sys.argv)>7)
    pickle.dump(rec,open('rk_%s_%s.pkl'%(v,tag),'wb'));print("saved",v,tag,len(rec),"%.0fs"%(time.time()-t0),flush=True)
