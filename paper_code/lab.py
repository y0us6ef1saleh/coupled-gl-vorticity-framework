import numpy as np,pickle,sys
from multiprocessing import Pool
from hyb2 import *
def label(args):
    key,k=args;Re=key[0];U=TR[key][k][2]
    try:
        c,ph,pl,A,B=mode(U,Re);p=norm(ph);R=2*AL*np.real(1j*(D@p)*np.conj(p))
        return key,k,AL*c.imag,R
    except Exception: return key,k,np.nan,None
if __name__=="__main__":
    jobs=[(k,i) for k in F for i in range(0,len(TR[k]),2)]
    pool=Pool(2);out=pool.map(label,jobs,chunksize=50)
    pickle.dump(out,open('labels.pkl','wb'));print("labels",len(out),"nan:",sum(1 for o in out if o[3] is None))
