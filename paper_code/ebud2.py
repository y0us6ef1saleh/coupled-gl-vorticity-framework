import sys,pickle,numpy as np,warnings;warnings.filterwarnings("ignore")
exec(open('ebud.py').read().split("for t in times:")[0])
base=[(1,1),(0,2),(0,4),(1,3),(0,6)]
def fnorm(F,mode):
    a,b=F[mode];return np.sqrt(ts.w@abs(a)**2+ts.w@abs(b)**2)
for t in times:
    X=[r for r in R if abs(r[0]-t)<1e-6][0];_,U,V,E=X
    FF,_=ts.nl(U,V,E)
    print("== t=%d"%t)
    for tgt in [(0,4),(1,3)]:
        keep=set(base);Vb,Eb=restr(V,E,keep);Fb,_=ts.nl(U,Vb,Eb)
        a=FF[tgt];b=Fb[tgt]
        err=np.sqrt(ts.w@abs(a[0]-b[0])**2+ts.w@abs(a[1]-b[1])**2)/fnorm(FF,tgt)
        print(" target",tgt,"|F_full|=%.2e  rel.err of forcing using base %s: %.3f"%(fnorm(FF,tgt),sorted(keep),err))
        rows=[]
        for k in modes:
            if k in keep or k==(0,0): continue
            Vk,Ek=restr(V,E,keep|{k});Fk,_=ts.nl(U,Vk,Ek)
            d=np.sqrt(ts.w@abs(Fk[tgt][0]-b[0])**2+ts.w@abs(Fk[tgt][1]-b[1])**2)/fnorm(FF,tgt);rows.append((k,d))
        rows.sort(key=lambda r:-r[1]);print("   top missing contributors (rel. to |F_full|):",", ".join("%s %.3f"%r for r in rows[:6]))
