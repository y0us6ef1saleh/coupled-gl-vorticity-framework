import numpy as np, pickle, sys
from td2 import *
sp=1.6823937523971748e-06
R2h,R4h=9.4804e6,1.5827e11
def reduced(Re,a0,T,dt,bh=sp*R2h,eh=sp*R4h,nrec=10.0,mean=True,harm=True):
    U=1-y**2;A=a0;t=0;rec=[];cg=None;pvec=None
    Mi=I-dt*D2/Re
    # BC rows
    Mi=Mi.copy();Mi[0]=0;Mi[0,0]=1;Mi[N]=0;Mi[N,N]=1;Mi=np.linalg.inv(Mi)
    one=np.ones(N+1);one[0]=0;one[N]=0
    Ub=Mi@one
    # Clenshaw-Curtis weights
    th=np.pi*np.arange(N+1)/N;w=np.zeros(N+1);v=np.ones(N-1)
    w[0]=w[N]=1/(N**2-1)
    for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
    v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N
    nxt=0
    for s in range(int(T/dt)):
        try:
            c,ph=os_U(U,Re,cg=cg,pv=pvec);ph=ph/EN(ph);ph=ph*np.exp(-1j*np.angle(ph[i0]));cg=c;pvec=ph
        except ValueError:
            print('eig lost at t=%g A=%g maxU=%g c_prev=%s'%(t,A,np.max(abs(U)),cg));break
        sig=AL*c.imag
        Rxy=2*A**2*AL*np.real(1j*(D@ph)*np.conj(ph))
        src=-(D@Rxy) if mean else 0*U
        Ua=Mi@(np.where((np.arange(N+1)==0)|(np.arange(N+1)==N),0,U+dt*src))
        G=(4/3-w@Ua)/(dt*(w@Ub)); U=Ua+G*dt*Ub if mean else U
        dA=sig*A-(bh*A**3+eh*A**5 if harm else 0)
        A=A+dt*dA;t+=dt
        if t>=nxt: rec.append((t,A,sig,U.copy()));nxt+=nrec
    return rec
if __name__=="__main__":
    Re=float(sys.argv[1]);a0=float(sys.argv[2]);T=float(sys.argv[3])
    rec=reduced(Re,a0,T,1.0)
    pickle.dump(rec,open('red_%s.pkl'%sys.argv[4],'wb'))
    print([(round(r[0]),float("%.4g"%r[1])) for r in rec[::max(1,len(rec)//12)]])
