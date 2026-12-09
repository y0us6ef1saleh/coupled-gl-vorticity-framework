import pickle,numpy as np
d=pickle.load(open('dns_lin.pkl','rb'));x=d['x'];y=d['y'];r=d['res'][1]
print(type(r),np.shape(r),d['om'])
a=np.abs(r).max(axis=1) if r.shape[0]==len(x) else np.abs(r).max(axis=0)
ph=np.unwrap(np.angle(r[:,np.argmax(np.abs(r).max(axis=0))] if r.shape[0]==len(x) else r[np.argmax(np.abs(r).max(axis=1)),:]))
for lo,hi in [(120,200),(200,300),(300,450),(450,600)]:
    m=(x>=lo)&(x<=hi)
    ai=-np.polyfit(x[m],np.log(a[m]),1)[0]; ar=np.polyfit(x[m],ph[m],1)[0]
    print(lo,hi,'alpha_i=%.5f alpha_r=%.5f'%(ai,ar))
print('LST: ai=-0.008117 ar=0.269987 at Re1100 (local Re grows with x)')
