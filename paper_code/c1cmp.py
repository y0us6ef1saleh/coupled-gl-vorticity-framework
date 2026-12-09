import pickle,sys,numpy as np
from cmp3d import y,ys,w
rec,st=pickle.load(open('c1_%s.pkl'%sys.argv[1],'rb'));ref=pickle.load(open(sys.argv[2],'rb'));step=int(sys.argv[3]) if len(sys.argv)>3 else 1
print("t  v11 c1/ref   v02 c1/ref   mean err   v13 c1/ref   | Reg(growth) ")
mx=[0,0,0]
for i,((t,U,V,E),(t2,U2,V2,E2)) in enumerate(zip(rec,ref)):
    d=U2-(1-y**2);e=np.sqrt(w@(U-U2)**2)/np.sqrt(w@d**2+1e-30)
    a=abs(V[(1,1)][ys]);b=abs(V2[(1,1)][ys]);c=abs(V[(0,2)][ys]);dd=abs(V2[(0,2)][ys])
    mx=[max(mx[0],abs(a/b-1)),max(mx[1],abs(c/dd-1)),max(mx[2],e)]
    if (i+1)%step==0: print("%5d %.3e/%.3e (%+.1f%%)  %.3e/%.3e (%+.1f%%)  %.3f   %.2e/%.2e"%(t,a,b,100*(a/b-1),c,dd,100*(c/dd-1),e,abs(V[(1,3)][ys]),abs(V2[(1,3)][ys])))
print("max v11 %.1f%% v02 %.1f%% mean %.1f%%"%tuple(100*x for x in mx))
