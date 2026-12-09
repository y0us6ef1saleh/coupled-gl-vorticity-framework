import pickle,sys,numpy as np
from pp import cheb
D,y=cheb(64);ys=np.argmin(abs(y-0.5))
w=np.zeros(65);th=np.pi*np.arange(65)/64;v=np.ones(63);N=64;w[0]=w[N]=1/(N**2-1)
for k in range(1,N//2): v-=2*np.cos(2*k*th[1:-1])/(4*k*k-1)
v-=np.cos(N*th[1:-1])/(N**2-1);w[1:-1]=2*v/N
def cmp(f_red,f_tr,step=5):
    a=pickle.load(open(f_red,'rb'));b=pickle.load(open(f_tr,'rb'))
    print("  t   v11(red/truth)   v02(red/truth)   meanflow rel err   v13(red/truth)")
    for i in range(0,len(a),max(1,step)):
        t,U,V,E=a[i];t2,U2,V2,E2=b[i];d=U2-(1-y**2)
        e=np.sqrt(w@(U-U2)**2)/np.sqrt(w@d**2+1e-30)
        r13=(abs(V[(1,3)][ys]) if (1,3) in V else float('nan'))
        print("%5d  %.3e/%.3e  %.3e/%.3e   %.3f   %.2e/%.2e"%(t,abs(V[(1,1)][ys]),abs(V2[(1,1)][ys]),abs(V[(0,2)][ys]),abs(V2[(0,2)][ys]),e,r13,abs(V2[(1,3)][ys])))
if __name__=="__main__": cmp(sys.argv[1],sys.argv[2],int(sys.argv[3]))
