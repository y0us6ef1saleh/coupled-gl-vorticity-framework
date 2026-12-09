import pickle,numpy as np
c=pickle.load(open('dns_nl_c.pkl','rb'));d=pickle.load(open('dns_nl_d.pkl','rb'))
print('spatial convergence: c (Nx1024,ny96,Nt512) vs d (Nx1536,ny128,Nt512)')
for k in (1,2,3):
    a=np.abs(c['res'][k]).max(axis=1);b=np.abs(d['res'][k]).max(axis=1)
    xs=np.arange(100,801,50.);ia=np.interp(xs,c['x'],a);ib=np.interp(xs,d['x'],b)
    print(' A%d rel diff at x=%s: max %.2f%%'%(k,'100..800',100*np.abs(ib/ia-1).max()),' at 600: %.2f%%, 700: %.2f%%'%(100*(ib/ia-1)[10],100*(ib/ia-1)[12]))
a=np.abs(c['res']['mean']).max(axis=1);b=np.abs(d['res']['mean']).max(axis=1)
xs=np.arange(400,801,50.);ia=np.interp(xs,c['x'],a);ib=np.interp(xs,d['x'],b);print(' mean (x 400..800) max rel diff %.2f%%'%(100*np.abs(ib/ia-1).max()))
print(' A1 saturation (x=800): c %.4f d %.4f'%(np.interp(800,c['x'],np.abs(c['res'][1]).max(axis=1)),np.interp(800,d['x'],np.abs(d['res'][1]).max(axis=1))))
