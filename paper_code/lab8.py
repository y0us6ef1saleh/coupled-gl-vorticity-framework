import numpy as np,pickle,glob,sys
from multiprocessing import Pool
from frozen import *
from pert import mode,norm
def one(f):
    key=tuple(float(x) for x in f.split('M8_')[1][:-4].split('_'));Re=key[0]
    tr=pickle.load(open(f,'rb'));ts=np.array([r[0] for r in tr]);A=np.array([r[4] for r in tr])
    dl=np.gradient(np.log(A),ts);rows=[]
    for k,r in enumerate(tr):
        U=r[2];P=r[5];Mm=P.shape[0]-1
        S=sum(2*n*AL*np.real(1j*(D@P[n])*np.conj(P[n])) for n in range(1,Mm+1))
        S1=2*AL*np.real(1j*(D@P[1])*np.conj(P[1]))
        try:
            c,ph,pl,_,_=mode(U,Re);sig=AL*c.imag
        except Exception: sig=np.nan
        rows.append((ts[k],A[k],U.copy(),sig,dl[k],S,S1))
    return key,rows
if __name__=="__main__":
    fs=sorted(glob.glob('truth5_M8_*.pkl'));out=dict(Pool(2).map(one,fs))
    pickle.dump(out,open('lab8.pkl','wb'));print(len(out))
