import warnings;warnings.filterwarnings("ignore")
from phys3run import *
from sklearn.neural_network import MLPRegressor
X,G=pickle.load(open('gain.pkl','rb'));m=X[:,0]>np.log(0.012);X,G=X[m],G[m]
mg=MLPRegressor(hidden_layer_sizes=(16,16),alpha=1e-3,max_iter=4000,random_state=0).fit(X,G)
gfun=lambda A,Re:float(np.clip(mg.predict(np.array([[np.log(A),(Re-5600)/300]]))[0],0.5,1.0))
def rung(Re,a0,T=3500,dt=0.05,out=10):
    P=np.zeros((4,N+1),complex);P[0]=y-y**3/3;c,v=os_U(1-y**2,Re);P[1]=v/v[i0]*a0
    Ainv,Bm=build(Re,dt);Jp=None;rec=[];t=0
    for s in range(int(T/dt)):
        if not np.isfinite(P).all() or np.abs(P[1]).max()>1: rec.append((t,float('inf'),np.zeros(N+1)));break
        if np.abs(P[2]).max()>0:
            Om,_=omega(P,Re);P[3]=gfun(EN(P[1]),Re)*psi3_phys(P,Re,Om)
        J=Jterm(P);Jx=1.5*J-0.5*Jp if Jp is not None else J
        for n in range(3):
            r=Bm[n]@P[n]-dt*Jx[n];r[0]=2/3 if n==0 else 0;r[N]=-2/3 if n==0 else 0;r[1]=0;r[N-1]=0;P[n]=Ainv[n]@r
        Jp=J;t+=dt
        if s%int(out/dt)==0: rec.append((t,EN(P[1]),np.real(D@P[0]).copy()))
    return rec
if __name__=="__main__":
    k=(float(sys.argv[1]),float(sys.argv[2]));rc=rung(*k);ref=C.RAW[k]
    print(k," M=2+g*phys psi3: t_end %d max|dlogA| %.3f final %.3f meanflow %.3f"%err(rc,ref)," A_final %.4f ref %.4f"%(rc[-1][1],ref[-1][4]))
