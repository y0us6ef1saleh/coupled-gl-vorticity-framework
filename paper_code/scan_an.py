import pickle,sys,os,numpy as np
from cmp3d import y,ys,w
def ld(f): return pickle.load(open(f,'rb')) if os.path.exists(f) else None
def an(ang,a,ref28,ref20,red,tag):
    r28,r20,m2=ld(ref28),ld(ref20),ld(red)
    if r28 is None or r20 is None or m2 is None: print(tag,"missing");return
    # window: last time up to which m20 and m28 agree to 2% in v11 and 1% on mean-flow deviation (all earlier)
    tw=0
    for x,z in zip(r28,r20):
        v=abs(x[2][(1,1)][ys]);d=abs(z[2][(1,1)][ys])
        if abs(d/v-1)>0.02 or abs(abs(z[2][(0,2)][ys])/abs(x[2][(0,2)][ys])-1)>0.02: break
        tw=x[0]
    e1=e2=e3=0;n=0;tf=m2[-1][0]
    pk=max(abs(x[2][(1,1)][ys]) for x in r28 if x[0]<=tw)
    for (t,U,V,E),(t2,U2,V2,E2) in zip(m2,r28):
        if t>tw-10: break
        d=U2-(1-y**2);e3=max(e3,np.sqrt(w@(U-U2)**2)/np.sqrt(w@d**2+1e-30))
        e1=max(e1,abs(abs(V[(1,1)][ys])/abs(V2[(1,1)][ys])-1) if abs(V2[(1,1)][ys])>0.2*pk else 0);e2=max(e2,abs(abs(V[(0,2)][ys])/abs(V2[(0,2)][ys])-1));n+=1
    vmax=max(abs(x[2][(1,1)][ys]) for x in r28 if x[0]<=tw)
    print("%s window t<=%d (M2 ran to %d) peak v11 %.2e | max err v11 %.1f%% v02 %.1f%% mean %.1f%%"%(tag,tw,tf,vmax,100*e1,100*e2,100*e3))
for ang in (60,45):
    for a in ('3e-4','4e-4'):
        an(ang,a,'tr_R%d_%s_28.pkl'%(ang,a),'tr_R%d_%s_20.pkl'%(ang,a),'rk_M2_r%d_%s.pkl'%(ang,a),"%d° a0=%s"%(ang,a))
