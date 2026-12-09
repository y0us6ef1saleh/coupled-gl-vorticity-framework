"""DNS (parallel-base, spatial) vs parallel NPSE (4 modes) started from the DNS fundamental at x=100. Same Re=1100, omega=86e-6*Re."""
import pickle,sys,numpy as np
tags=sys.argv[1:]
n=pickle.load(open('par_spatial_1100.pkl','rb'));xn=n['x']-n['x'][0]+100
for tag in tags:
    d=pickle.load(open('dns_%s.pkl'%tag,'rb'));x=d['x'];r=d['res']
    A=lambda k:np.abs(r[k]).max(axis=1)
    # mean-flow comparison: remove the uniform free-stream offset of the k=0 mode (value at y_max)
    mb=np.abs(r['mean'])
    print('\n== DNS',tag,'vs NPSE: relative difference (NPSE-DNS)/DNS')
    print('  x    A1_DNS    dA1%   A2_DNS    dA2%   ubar_DNS(off-removed) dUbar%')
    for xx in [150,200,300,400,500,550,600,650,700]:
        i=np.argmin(abs(x-xx))
        a1=np.interp(xx,xn,n['A1']);a2=np.interp(xx,xn,n['A2'])
        off=np.abs(r['mean'][i,-1]);ub=np.abs(r['mean'][i]-r['mean'][i,-1]).max()
        un=np.interp(xx,xn,np.abs(n['ub']).max(axis=1))
        print('%5d %.3e %+6.1f  %.3e %+6.1f   %.3e %+6.1f'%(xx,A(1)[i],100*(a1/A(1)[i]-1),A(2)[i],100*(a2/A(2)[i]-1),ub,100*(un/ub-1)))
if len(tags)>1:
    d1=pickle.load(open('dns_%s.pkl'%tags[0],'rb'));d2=pickle.load(open('dns_%s.pkl'%tags[1],'rb'))
    if d1['x'].shape==d2['x'].shape:
        print('\n== DNS',tags[0],'vs',tags[1])
        m=(d1['x']>=100)&(d1['x']<=800)
        for k in (1,2):
            a=np.abs(d1['res'][k]).max(axis=1)[m];b=np.abs(d2['res'][k]).max(axis=1)[m];print(' A%d max rel diff %.2f%%'%(k,100*np.abs(b/a-1).max()))
