import pickle,os,numpy as np
from cmp3d import y,ys,w
ld=lambda f:pickle.load(open(f,'rb'))
def an(ang,a):
    r28=ld('tr_R%d_%s_38.pkl'%(ang,a)) if ang==30 else ld('tr_R%d_%s_28.pkl'%(ang,a));r20=ld('tr_R%d_%s_28.pkl'%(ang,a)) if ang==30 else ld('tr_R%d_%s_20.pkl'%(ang,a));f=('rk_M3_r%d_%s.pkl' if ang==30 else 'rk_M2_r%d_%s.pkl')%(ang,a)
    if not os.path.exists(f): print(ang,a,"missing");return
    m2=ld(f);tw=0
    for x,z in zip(r28,r20):
        if abs(abs(z[2][(1,1)][ys])/abs(x[2][(1,1)][ys])-1)>0.02 or abs(abs(z[2][(0,2)][ys])/abs(x[2][(0,2)][ys])-1)>0.02: break
        tw=x[0]
    pk=max(abs(x[2][(1,1)][ys]) for x in r28 if x[0]<=tw)
    hi=[];lo=[];v2=[];mf=[]
    for (t,U,V,E),(t2,U2,V2,E2) in zip(m2,r28):
        if t>tw: break
        d=U2-(1-y**2);mf.append(np.sqrt(w@(U-U2)**2)/np.sqrt(w@d**2+1e-30))
        v2.append(abs(abs(V[(0,2)][ys])/abs(V2[(0,2)][ys])-1))
        r=abs(abs(V[(1,1)][ys])/abs(V2[(1,1)][ys])-1);q=abs(V2[(1,1)][ys])/pk
        (hi if q>=0.4 else lo if q>=0.1 else []).append(r)
    print("%d° a0=%s: ref window t<=%d, M2 ran to %d | v11>=0.4pk: max %.1f%% | 0.1-0.4pk: max %.1f%% | v02 max %.1f%% | mean-flow max %.1f%%"%(ang,a,tw,m2[-1][0],100*max(hi+[0]),100*max(lo+[0]),100*max(v2),100*max(mf)))
for ang in (30,):
    for a in ('3e-4','4e-4'): an(ang,a)
