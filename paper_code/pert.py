import numpy as np,scipy.linalg as sl
from td2 import D,D2,I,N,AL,y,i0,EN
Lm=D2-AL**2*I
def build(U,Re):
    A=-((Lm@Lm)/(1j*AL*Re)-np.diag(U)@Lm+np.diag(D2@U));B=Lm.astype(complex).copy()
    for r in (0,1,N-1,N):A[r]=0;B[r]=0
    A[0,0]=1;A[N,N]=1;A[1]=D[0];A[N-1]=D[N];return A,B
def mode(U,Re,pv=None,cg=None):
    A,B=build(U,Re);w,vl,vr=sl.eig(A,B,left=True,right=True);ok=np.isfinite(w)&(abs(w)<10)
    cand=np.where(ok&(w.real>0.02)&(w.real<0.8)&(abs(w.imag)<0.3))[0]
    if cg is not None:
        near=cand[abs(w[cand]-cg)<0.05]
        if len(near)>0: cand=near
    if pv is None: i=cand[np.argmax(w[cand].imag)]
    else:
        vn=vr[:,cand]/np.linalg.norm(vr[:,cand],axis=0);i=cand[np.argmax(abs(np.conj(pv/np.linalg.norm(pv))@vn))]
    return w[i],vr[:,i],vl[:,i],A,B
def norm(ph,ref=None):
    ph=ph/EN(ph)
    return ph*np.exp(-1j*np.angle(np.conj(ref)@ph)) if ref is not None else ph*np.exp(-1j*np.angle(ph[i0]))
def dphi(U,Re,dU,c,ph,pl,A,B):
    """first-order change of normalized eigenfunction and of c for U->U+dU"""
    dA=np.diag(dU)@Lm-np.diag(D2@dU)
    for r in (0,1,N-1,N): dA[r]=0
    den=np.conj(pl)@(B@ph);dc=(np.conj(pl)@(dA@ph))/den
    rhs=dc*(B@ph)-dA@ph
    M=np.vstack([A-c*B,np.conj(ph)[None,:]]);rr=np.concatenate([rhs,[0]])
    dp=np.linalg.lstsq(M,rr,rcond=None)[0]
    return dc,dp
def kappa(U,Re,dUdt,c,ph,pl,A,B):
    """real part of -l^H B d(phi_hat)/dt / (l^H B phi_hat), normalized phi_hat, phase-aligned"""
    dc,dp=dphi(U,Re,dUdt,c,ph,pl,A,B);eps=1e-4
    p0=norm(ph);p1=norm(ph+eps*dp,p0);dph=(p1-p0)/eps
    return np.real(-(np.conj(pl)@(B@dph))/(np.conj(pl)@(B@p0))),dc,p0,dph
