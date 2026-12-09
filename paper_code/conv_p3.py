import pickle,numpy as np,sys
from pp import cheb
D,y=cheb(64);ys=21
pairs=[l.split() for l in open('pairs_p3.txt')]
for lo,hi in pairs:
    A=pickle.load(open('g3_%s.pkl'%lo,'rb'));B=pickle.load(open('g3_%s.pkl'%hi,'rb'))
    n=min(len(A),len(B));tw=None;out=[]
    for i in range(n):
        t=A[i][0]
        r=[abs(A[i][2][m][ys])/abs(B[i][2][m][ys])-1 if abs(B[i][2][m][ys])>0 else 0 for m in ((1,1),(0,2))]
        out.append((t,max(abs(x) for x in r)))
    ok=[t for t,e in out if e<=0.02]
    bad=[t for t,e in out if e>0.02]
    first_bad=min(bad) if bad else None
    print("%-22s len %d/%d  max diff %.2f%%  first >2%% at t=%s  last t=%g"%(lo+'|'+hi,len(A),len(B),100*max(e for _,e in out),first_bad,out[-1][0]))
