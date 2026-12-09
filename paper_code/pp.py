import numpy as np, scipy.linalg as sl
def cheb(N):
    x=np.cos(np.pi*np.arange(N+1)/N); c=np.hstack([2,np.ones(N-1),2])*(-1)**np.arange(N+1)
    X=np.tile(x,(N+1,1)).T; dX=X-X.T
    D=np.outer(c,1/c)/(dX+np.eye(N+1)); D=D-np.diag(D.sum(1)); return D,x
def os_eig(Re,al,N=64):
    D,y=cheb(N); D2=D@D; D4=D2@D2; I=np.eye(N+1)
    U=1-y**2; Upp=-2*np.ones(N+1)
    L=D2-al**2*I
    A=(L@L)/(1j*al*Re)-np.diag(U)@L+np.diag(Upp)   # (U-c)L psi - U'' psi = LL/(i al Re) psi -> -c L psi = A psi
    # c L psi = -A psi  => generalized: (-A) psi = c L psi
    Am=-A.copy(); Bm=L.astype(complex).copy()
    for r in (0,1,N-1,N): Am[r]=0;Bm[r]=0
    Am[0,0]=1;Am[N,N]=1; Am[1]=D[0]; Am[N-1]=D[N]
    w,v=sl.eig(Am,Bm)
    ok=np.isfinite(w)&(np.abs(w)<10)
    w=w[ok];v=v[:,ok];i=np.argmax(w.imag)
    return w[i],v[:,i],y,D
if __name__=="__main__":
    al=1.02056
    for Re in (5700,5772.22,5800):
        c,_,_,_=os_eig(Re,al); print(Re,c,(al*c.imag))
