import re,glob,collections
asu={'1.92e6':0.78,'2.19e6':0.73,'2.37e6':0.58,'2.73e6':0.45,'3.27e6':0.33,'3.73e6':0.30}
d=collections.defaultdict(dict)
for f in glob.glob('/tmp/claude-0/runs/p2/p_*.log'):
    m=re.search(r'p_(.+)_(0\.\d+)\.log',f);R,L=m.group(1),m.group(2)
    t=open(f).read().strip().splitlines()[-1]
    if not t.startswith('x_tr'): d[R][L]='running/failed';continue
    r=eval(re.search(r'(\{.*?\})',t).group(1));u=float(re.search(r'x=0.74: ([\d.]+)',t).group(1));d[R][L]=(r,u)
for L in ['0.004','0.005','0.006']:
    f='/tmp/claude-0/runs/p2/r_0.0014_%s.log'%L;t=open(f).read().strip().splitlines()[-1];r=eval(re.search(r'(\{.*?\})',t).group(1));u=float(re.search(r'x=0.74: ([\d.]+)',t).group(1));d['3.27e6'][L]=(r,u)
for R in sorted(asu,key=float):
    print('Re_c',R,'ASU',asu[R])
    best={0.10:None,0.15:None,0.20:None};umax=0
    for L,v in sorted(d[R].items()):
        if v=='running/failed': print('  ',L,v);continue
        r,u=v;print('  lam',L,{k:(None if x is None else round(x,3)) for k,x in r.items() if k<0.25},'urms@0.74',u)
        umax=max(umax,u)
        for th in best:
            x=r.get(th)
            if x is not None and (best[th] is None or x<best[th]): best[th]=x
    print('  min over lam:',{k:(None if x is None else round(x,3)) for k,x in best.items()},' max urms/Ue at 0.74:',umax,' primary vs ASU:', None if best[0.15] is None else '%+.1f%%'%(100*(best[0.15]-asu[R])/asu[R]))
