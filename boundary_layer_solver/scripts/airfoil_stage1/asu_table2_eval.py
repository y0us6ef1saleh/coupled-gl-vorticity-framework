import pickle,numpy as np,os,glob
T2={'1.92e6':0.78,'2.19e6':0.73,'2.37e6':0.58,'2.73e6':0.45,'3.27e6':0.33,'3.73e6':0.30}
def xN(env,xs,Nc):
    j=np.where(env>=Nc)[0]
    if not len(j): return None
    if j[0]==0: return xs[0]
    return float(np.interp(Nc,[env[j[0]-1],env[j[0]]],[xs[j[0]-1],xs[j[0]]]))
print('Re_c     x_tr(pub)  | A: x(N=6.4) x(N=6.8) Nmax(0.75) | B: x(N=6.4) x(N=6.8) Nmax(0.75)')
for R,xt in T2.items():
    row='%s   %.2f      |'%(R,xt)
    for c in 'AB':
        f='/tmp/claude-0/runs/T%s_%s/swept_T%s_%s.pkl'%(c,R,c,R)
        if not os.path.exists(f): row+='   (pending)                    |';continue
        d=pickle.load(open(f,'rb'));env=d['N'].max(0);xs=d['xs']/d['sq']
        a=xN(env,xs,6.4);b=xN(env,xs,6.8)
        row+='  %s  %s   %5.2f     |'%('%.3f'%a if a else '  -  ','%.3f'%b if b else '  -  ',env.max())
    print(row)
