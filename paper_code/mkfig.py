import pickle,numpy as np,matplotlib
matplotlib.use("Agg");import matplotlib.pyplot as plt
from cmp3d import y,ys,w
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5,"lines.linewidth":1.6,"font.family":"serif","mathtext.fontset":"cm"})
B,O,G="#257de0","#f47230","#00b894";TXT="#333333"
# Fig 1: growth-rate budget 45 deg a0=2e-4
r=np.array(pickle.load(open('c1lam.pkl','rb')));t,A,lf,lU,lS,l0,ens,Es=r.T;m=t<=1000
fig,ax=plt.subplots(figsize=(5.4,3.1))
ax.axhline(0,color="#999",lw=0.8)
ax.plot(t[m],1e3*(lU-l0)[m],color=O,ls="--",label=r"mean-flow distortion only")
ax.plot(t[m],1e3*(lS-l0)[m],color=G,ls="-.",label=r"streaks only")
ax.plot(t[m],1e3*(lf-l0)[m],color=B,ls="-",label=r"full base (net)")
ax.set_xlabel(r"$t$");ax.set_ylabel(r"$\Delta\lambda\ (\times10^{-3})$");ax.legend(frameon=False,fontsize=8,loc="lower left")
fig.tight_layout();fig.savefig("paper/fig_budget.pdf");plt.close(fig)
# Fig 2: C1 vs reference
ref=pickle.load(open('tr_S45e12.pkl','rb'))
def ser(f):
    d=pickle.load(open(f,'rb'));rec=d[0] if isinstance(d,tuple) else d
    return np.array([r[0] for r in rec]),np.array([abs(r[2][(1,1)][ys]) for r in rec]),np.array([abs(r[2][(0,2)][ys]) for r in rec])
tr=np.array([r[0] for r in ref]);v11=np.array([abs(r[2][(1,1)][ys]) for r in ref]);v02=np.array([abs(r[2][(0,2)][ys]) for r in ref])
ta,a1,_=ser('c1_A1.pkl');tg,g1,g02=ser('c1_G2.pkl')
fig,ax=plt.subplots(1,2,figsize=(6.6,2.9))
ax[0].plot(tr[:100],1e4*v11[:100],color="#333",lw=2.4,alpha=0.5,label="reference ($m\\leq12$)")
ax[0].plot(ta,1e4*a1,color=O,ls="--",label="C1, no lag correction")
ax[0].plot(tg,1e4*g1,color=B,ls="-",label="C1 + lag correction")
ax[0].set_xlabel(r"$t$");ax[0].set_ylabel(r"$|v_{11}(y^*)|\ (\times10^{-4})$");ax[0].legend(frameon=False,fontsize=7.5)
ax[1].plot(tr[:100],1e4*v02[:100],color="#333",lw=2.4,alpha=0.5,label="reference")
ax[1].plot(tg,1e4*g02,color=B,ls="-",label="C1 + lag correction")
ax[1].set_xlabel(r"$t$");ax[1].set_ylabel(r"$|v_{02}(y^*)|\ (\times10^{-4})$");ax[1].legend(frameon=False,fontsize=7.5)
fig.tight_layout();fig.savefig("paper/fig_c1.pdf");plt.close(fig)
print("ok")
