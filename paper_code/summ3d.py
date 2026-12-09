import pickle,sys,numpy as np
from cmp3d import *
def summ(fr,ft,tmin=100):
    a=pickle.load(open(fr,'rb'));b=pickle.load(open(ft,'rb'));e11=[];e02=[];em=[];e13=[]
    for (t,U,V,E),(t2,U2,V2,E2) in zip(a,b):
        if t<tmin: continue
        e11.append(abs(abs(V[(1,1)][ys])/abs(V2[(1,1)][ys])-1));e02.append(abs(abs(V[(0,2)][ys])/abs(V2[(0,2)][ys])-1))
        d=U2-(1-y**2);em.append(np.sqrt(w@(U-U2)**2)/np.sqrt(w@d**2+1e-30));e13.append(abs(abs(V[(1,3)][ys])/abs(V2[(1,3)][ys])-1))
    f=lambda x:"max %.3f median %.3f"%(max(x),np.median(x))
    print(fr,"t>%d: v11 rel err %s | v02 %s | v13 %s | mean-flow %s"%(tmin,f(e11),f(e02),f(e13),f(em)))
if __name__=="__main__":
    for fr,ft in zip(sys.argv[1::2],sys.argv[2::2]): summ(fr,ft)
