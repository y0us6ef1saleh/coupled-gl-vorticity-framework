import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
from ts3d import *
from cmp3d import y,ys,w
class Diag:
    def __init__(s,Re,modes,Nx=8):
        s.ts=TS(Re,modes,64,Nx,0.05);s.N=64;s.Re=Re
        s.Mx={}
        for m in s.ts.modes:
            Ai,B,Aei,Be,k2,L=s.ts.M[m];Mx=L.astype(complex).copy();N=s.N
            Mx[0]=0;Mx[0,0]=1;Mx[N]=0;Mx[N,N]=1;Mx[1]=s.ts.D[0];Mx[N-1]=s.ts.D[N];s.Mx[m]=np.linalg.inv(Mx)
    def rhs(s,U,V,E,modes):
        ts=s.ts;nlv,h0=ts.nl(U,V,E);out={};N=s.N
        for m in modes:
            Ai,B,Aei,Be,k2,L=ts.M[m]
            r=(L@L)@V[m]/s.Re+nlv[m][0];r=r.copy();r[[0,1,N-1,N]]=0
            dv=s.Mx[m]@r
            if m[1]>0:
                re=(L@E[m])/s.Re+nlv[m][1];re=re.copy();re[[0,N]]=0
                # eta eq: eta_t = rhs, walls eta=0 -> eta_t=0
                de=re
            else: de=np.zeros(N+1,complex)
            out[m]=(dv,de)
        return out
    def growth(s,U,V,E,m=(1,1)):
        d=s.rhs(U,V,E,[m])[m][0];v=V[m];return np.sum(s.ts.w*np.conj(v)*d)/np.sum(s.ts.w*abs(v)**2)
    def eig(s,U,Vb,Eb,pert,vtrue,im0=None):
        """linearise about base (U,Vb,Eb: base modes only, pert modes zero); return eigenvalue best matching vtrue(1,1)"""
        N=s.N;nb=N+1;n=len(pert);dim=2*nb*n
        # unknown layout: for each pert mode: v (nb) then e (nb)
        def setx(V,E,x,ph=0):
            for i,m in enumerate(pert):
                V[m]=x[2*i*nb:(2*i+1)*nb].copy();E[m]=x[(2*i+1)*nb:(2*i+2)*nb].copy()
        def f(x):
            V={k:v.copy() for k,v in Vb.items()};E={k:v.copy() for k,v in Eb.items()};setx(V,E,x)
            r=s.rhs(U,V,E,pert);return np.concatenate([np.concatenate([r[m][0],r[m][1]]) for m in pert])
        J=np.zeros((dim,dim),complex);d=1e-8
        for j in range(dim):
            x=np.zeros(dim,complex);x[j]=d;J[:,j]=(f(x)-f(-x))/(2*d)
        lam,Vec=np.linalg.eig(J)
        v0=vtrue/np.sqrt(np.sum(s.ts.w*abs(vtrue)**2));best=None
        for k in range(dim):
            vv=Vec[0:nb,k]
            nn=np.sqrt(np.sum(s.ts.w*abs(vv)**2))
            if nn<1e-12: continue
            if im0 is not None and abs(lam[k].imag-im0)>0.01: continue
            ov=abs(np.sum(s.ts.w*np.conj(v0)*vv))/nn
            if best is None or ov>best[0]: best=(ov,lam[k],k)
        return best
if __name__=="__main__":
    Re=float(sys.argv[1]);f=sys.argv[2];times=[int(x) for x in sys.argv[3].split(',')]
    R=pickle.load(open(f,'rb'));modes=[m for m in R[0][2].keys()]
    D=Diag(Re,modes,8)
    print("t  |v11|   g_true(Re,Im)   g0[U only] (Re,Im,ov)   gs[U+streaks] (Re,Im,ov)")
    for t in times:
        X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X
        g=D.growth(U,V,E)
        # base: mean only
        zV={k:0*v for k,v in V.items()};zE={k:0*v for k,v in E.items()}
        b0=D.eig(U,zV,zE,[(1,1)],V[(1,1)],g.imag)
        Vs={k:(v if k[0]==0 else 0*v) for k,v in V.items()};Es={k:(v if k[0]==0 else 0*v) for k,v in E.items()}
        bs=D.eig(U,Vs,Es,[(1,1),(1,3),(1,5),(1,7)],V[(1,1)],g.imag)
        print(t,"%.2e  (%.3e,%.4f)  (%.3e,%.4f,%.3f)  (%.3e,%.4f,%.3f)"%(abs(V[(1,1)][ys]),g.real,g.imag,b0[1].real,b0[1].imag,b0[0],bs[1].real,bs[1].imag,bs[0]),flush=True)
