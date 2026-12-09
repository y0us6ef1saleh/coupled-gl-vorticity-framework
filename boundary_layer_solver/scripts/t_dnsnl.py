import pickle,numpy as np,sys
for tag in sys.argv[1:]:
    d=pickle.load(open('dns_%s.pkl'%tag,'rb'));x=d['x'];r=d['res']
    A=lambda k:np.abs(r[k]).max(axis=1)
    print(tag,'amp',d['amp'])
    print('   x     A1        A2        A3      max|ubar|')
    for xx in [100,150,200,250,300,350,400,450,500,600,700,800]:
        i=np.argmin(abs(x-xx));print('%5d %.3e %.3e %.3e %.3e'%(xx,A(1)[i],A(2)[i],A(3)[i],A('mean')[i]))
