import numpy as np
from pp import cheb, os_eig
AL=1.02056; N=48
D,y=cheb(N); D2=D@D; I=np.eye(N+1)
i0=np.argmin(abs(y-0.5))
class Sol:
    def __init__(s,M,freeze=False,Nx=None):
        s.M=M; s.freeze=freeze; s.Nx=Nx or max(16,4*M+4)
        s.nun=(N+1)*(1+2*M)+2
    def unpack(s,z):
        M=s.M; p0=z[:N+1]; P=[p0.astype(complex)]
        for n in range(1,M+1):
            a=z[(N+1)*(2*n-1):(N+1)*(2*n)]; b=z[(N+1)*(2*n):(N+1)*(2*n+1)]; P.append(a+1j*b)
        return np.array(P),z[-2],5772.22*(1+z[-1])   # c, Re
    def pack(s,P,c,Re):
        z=[P[0].real]
        for n in range(1,s.M+1): z+= [P[n].real,P[n].imag]
        return np.concatenate(z+[[c],[Re/5772.22-1]])
    def res(s,z,a):
        M=s.M;Nx=s.Nx;P,c,Re=s.unpack(z)
        n=np.arange(M+1)[:,None]*AL
        Z=(P@D2.T)-n**2*P
        def phys(X):
            F=np.zeros((Nx//2+1,N+1),complex);F[:M+1]=X*Nx;return np.fft.irfft(F,Nx,axis=0)
        u=phys(P@D.T); v=phys(-1j*n*P); zx=phys(1j*n*Z); zy=phys(Z@D.T)
        J=np.fft.rfft((u*zx+v*zy),axis=0)[:M+1]/Nx
        # careful: need (u-c) zx
        J=J-c*(1j*n*Z)
        R=J-((Z@D2.T)-n**2*Z)/Re
        for k in range(M+1):
            nn=k*AL
            if k==0:
                R[0,0]=P[0,0]-2/3; R[0,N]=P[0,N]+2/3
                R[0,1]=(D@P[0])[0]; R[0,N-1]=(D@P[0])[N]
            else:
                R[k,0]=P[k,0];R[k,N]=P[k,N];R[k,1]=(D@P[k])[0];R[k,N-1]=(D@P[k])[N]
        if s.freeze: R[0]=P[0]-(y-y**3/3)
        out=[R[0].real]
        for k in range(1,M+1): out+=[R[k].real,R[k].imag]
        out.append([P[1,i0].real-a]); out.append([P[1,i0].imag])
        return np.concatenate(out)
def newton(sol,z,a,it=30,tol=1e-11,verbose=False):
    for k in range(it):
        r=sol.res(z,a); nr=np.linalg.norm(r)
        if verbose: print(k,nr)
        if nr<tol: break
        J=np.empty((len(r),len(z)));h=1e-7
        for j in range(len(z)):
            zz=z.copy();zz[j]+=h*max(1,abs(z[j]));J[:,j]=(sol.res(zz,a)-r)/(zz[j]-z[j])
        dz=np.linalg.lstsq(J,-r,rcond=None)[0]
        z=z+dz
    return z,nr
def init(sol,a):
    Rc=5772.22; c,v,_,_=os_eig(Rc,AL,N)
    v=v/v[i0]*a
    P=np.zeros((sol.M+1,N+1),complex);P[0]=y-y**3/3;P[1]=v
    return sol.pack(P,c.real,Rc)
def curve(M,fr,As):
    sol=Sol(M,fr); z=init(sol,As[0]); out=[]
    for a in As:
        z,nr=newton(sol,z,a,it=60,tol=1e-11)
        out.append((a,sol.unpack(z)[2]-5772.22,nr))
    return out
if __name__=="__main__":
    import pickle
    As=[0.0005,0.001,0.0015,0.002,0.003,0.004]
    res={}
    for M,fr in ((1,False),(2,False),(4,False),(4,True),(2,True)):
        o=curve(M,fr,As); res[(M,fr)]=o
        print("M",M,"freeze",fr)
        for a,d,nr in o: print("  a=%.4f dRe=%.4f res=%.1e dRe/a^2=%.0f"%(a,d,nr,d/a**2),flush=True)
    pickle.dump(res,open('pp_res.pkl','wb'))
