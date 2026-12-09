import numpy as np,pickle,glob,sys
from td2 import *
def process(f):
    Re=float(f.split('_')[2]);a0=float(f.split('_')[3][:-4])
    rec=pickle.load(open(f,'rb'));rows=[];cg=None;pv=None
    ts=np.array([r[0] for r in rec]);AE=np.array([r[4] for r in rec])
    lnA=np.log(AE);dl=np.gradient(lnA,ts)
    for k,r in enumerate(rec):
        c,ph=os_U(r[2],Re,cg=cg,pv=pv);cg=c;pv=ph
        rows.append((ts[k],AE[k],dl[k],AL*c.imag,c.real,np.abs(r[2]-(1-y**2)).max()))
    return Re,a0,np.array(rows)
if __name__=="__main__":
    out={}
    for f in sorted(glob.glob('truth_h_*.pkl')):
        Re,a0,R=process(f);out[(Re,a0)]=R;print(Re,a0,"done",flush=True)
    pickle.dump(out,open('feat.pkl','wb'))
