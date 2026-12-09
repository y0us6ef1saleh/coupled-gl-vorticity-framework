import os;os.environ['MM']='3';os.environ['NXX']='16'
import numpy as np,pickle,sys
import td5;from td5 import *
def gen(seed):
    rng=np.random.default_rng(seed);Re=float(rng.choice([5300,5450,5600,5750]));a0=float(rng.uniform(0.003,0.012));dt=0.05
    P=np.zeros((4,N+1),complex);P[0]=y-y**3/3;c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    # perturb mean-flow stream function with smooth BC-compatible bump and add random psi2
    w=(1-y**2)**2;P[0]=P[0]+rng.normal(0,0.004)*w*(y*(1-0)+rng.normal(0,1)*y**3)*0+rng.normal(0,0.003)*w*y*(1+rng.normal(0,1)*y**2)
    P[2]=rng.normal(0,1)*1e-3*(a0/0.01)**2*w*(1+rng.normal(0,.5)*y**2)*np.exp(1j*rng.uniform(0,6.28))
    Ainv,Bm=build(Re,dt);Jp=None;rec=[]
    for s in range(int(3000/dt)):
        J=Jterm(P);Jx=1.5*J-0.5*Jp if Jp is not None else J
        for n in range(4):
            r=Bm[n]@P[n]-dt*Jx[n];r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0;P[n]=Ainv[n]@r
        Jp=J
        if s%100==0:
            rec.append((s*dt,np.real(D@P[0]).copy(),P.copy()))
            if not np.isfinite(P).all() or np.abs(P[1]).max()>1: break
    return (Re,a0),rec
if __name__=="__main__":
    from multiprocessing import Pool
    out=Pool(2).map(gen,range(40));pickle.dump(out,open('aug.pkl','wb'));print([ (k,len(r)) for k,r in out][:6])
