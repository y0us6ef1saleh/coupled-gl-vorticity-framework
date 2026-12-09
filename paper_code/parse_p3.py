import re,numpy as np
cases=[('30','1e-4','7756.7','q30a'),('30','3e-4','7756.7','q30b'),('45','1e-4','9500','q45a'),('45','3e-4','9500','q45b'),('60','1e-4','13435','q60a'),('60','3e-4','13435','q60b'),('45','2e-4','8500','q45c'),('45','2e-4','11300','q45d'),
 ('30','2e-4','7756.7','b30a'),('30','4e-4','7756.7','b30b'),('45','4e-4','9500','b45b'),('60','2e-4','13435','b60a'),('60','4e-4','13435','b60b')]
pat=re.compile(r"^\s*(\d+) A=([\d.e+-]+) \| dlam: full ([+-][\d.e+-]+) U ([+-][\d.e+-]+) S ([+-][\d.e+-]+) \| nl ([+-][\d.e+-]+)")
print("th a0 Re | tmax maxnl maxfull maxU maxS ratio% | U<0 frac, S>0 frac")
for th,a,re_,tag in cases:
    R=[]
    for l in open(tag+'.log'):
        m=pat.match(l)
        if m: R.append([float(x) for x in m.groups()])
    if not R: print(th,a,re_,tag,'no data');continue
    R=np.array(R);t=R[:,0];f,U,S,nl=R[:,2],R[:,3],R[:,4],R[:,5]
    print("%s %s %s | t<=%d n=%d nl %.1e full %.1e U %.1e S %.1e ratio %.1f%% | Uneg %.2f Spos %.2f"%(th,a,re_,t.max(),len(t),abs(nl).max(),abs(f).max(),abs(U).max(),abs(S).max(),100*abs(nl).max()/abs(f).max(),(U<0).mean(),(S>0).mean()))
