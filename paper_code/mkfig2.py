import pickle,os,numpy as np,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cmp3d import y,ys,w
ld=lambda f:pickle.load(open(f,'rb'))
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':0.6,'lines.linewidth':1.2,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
C={'ref':'#222222','red':'#0072B2','o':'#D55E00','g':'#009E73','p':'#CC79A7','y':'#E69F00'}
v=lambda r,k=(1,1):np.array([abs(x[2][k][ys]) for x in r]);T=lambda r:np.array([x[0] for x in r])
def refs(a,ang):
    if ang==30: return ld('tr_R30_%s_38.pkl'%a),ld('tr_R30_%s_28.pkl'%a)
    return ld('tr_R%d_%s_28.pkl'%(ang,a)),ld('tr_R%d_%s_20.pkl'%(ang,a))
def window(r1,r2):
    tw=0
    for x,z in zip(r1,r2):
        if abs(abs(z[2][(1,1)][ys])/abs(x[2][(1,1)][ys])-1)>0.02 or abs(abs(z[2][(0,2)][ys])/abs(x[2][(0,2)][ys])-1)>0.02: break
        tw=x[0]
    return tw
cl=lambda ang,a:'rk_%s_r%d_%s.pkl'%('M3' if ang==30 else 'M2',ang,a)
# Fig A: validity curves  + error row
fig,ax=plt.subplots(3,3,figsize=(7.2,6.2),sharex='col')
for j,ang in enumerate((30,45,60)):
    for i,a in enumerate(('3e-4','4e-4')):
        r1,r2=refs(a,ang);tw=window(r1,r2);m=ld(cl(ang,a))
        a_=ax[i,j];sel=lambda r:[x for x in r if x[0]<=tw]
        R=sel(r1);M=sel(m)
        a_.plot(T(R),v(R)*1e4,color=C['ref'],label='reference');a_.plot(T(M),v(M)*1e4,'--',color=C['red'],label='closed model (M3 at 30$^\\circ$, else M2)')
        a_.set_title(r'$%d^\circ$, $a_0=%s$, $t\leq%d$'%(ang,a.replace('e-4','\\times10^{-4}'),tw),fontsize=7.5)
        if j==0:a_.set_ylabel(r'$|v_{11}(y^*)|\ (\times10^{-4})$')
        if i==0 and j==0:a_.legend(frameon=False,loc='upper left')
        n=min(len(R),len(M));e=np.abs(v(M)[:n]/v(R)[:n]-1)*100
        ax[2,j].semilogy(T(R)[:n],e+1e-3,color=C['o' if i else 'red'],label=r'$a_0=%s$'%a.replace('e-4','\\times10^{-4}'))
    ax[2,j].axhline(5,color='grey',lw=0.6,ls=':');ax[2,j].set_xlabel('$t$');ax[2,j].set_ylim(1e-2,2e2)
    if j==0:ax[2,j].set_ylabel(r'$v_{11}$ rel. error (%)')
    if j==1:ax[2,j].legend(frameon=False,loc='lower right',fontsize=7)
fig.tight_layout();fig.savefig('paper2/fig_validity.pdf');plt.close()
# Fig B: agreement windows
fig,ax=plt.subplots(1,3,figsize=(7.2,2.4),sharey=True)
for j,ang in enumerate((30,45,60)):
    for a,c in (('3e-4',C['red']),('4e-4',C['o'])):
        r1,r2=refs(a,ang);n=min(len(r1),len(r2));e=[abs(abs(z[2][(1,1)][ys])/abs(x[2][(1,1)][ys])-1)*100 for x,z in zip(r1,r2)]
        ax[j].semilogy(T(r1)[:n],np.array(e)+1e-4,color=c,label=r'$a_0=%s$'%a.replace('e-4','\\times10^{-4}'))
    if ang==60:
        r1=ld('tr_R60h28.pkl');r2=ld('tr_R60h20.pkl');n=min(len(r1),len(r2));e=[abs(abs(z[2][(1,1)][ys])/abs(x[2][(1,1)][ys])-1)*100 for x,z in zip(r1,r2)]
        ax[j].semilogy(T(r1)[:n],np.array(e)+1e-4,color=C['g'],label=r'$a_0=5\times10^{-4}$')
    ax[j].axhline(2,color='grey',lw=0.6,ls=':');ax[j].set_title(r'$%d^\circ$'%ang,fontsize=8);ax[j].set_xlabel('$t$');ax[j].set_ylim(1e-4,1e3)
ax[0].set_ylabel(r'$|v_{11}|$ difference between refs (%)');ax[2].legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout();fig.savefig('paper2/fig_windows.pdf');plt.close()
# Fig C: variants at 60 deg 5e-4
fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
R=ld('tr_R60h28.pkl');R8=ld('tr_R60h.pkl')
for a_,tmax in ((ax[0],165),(ax[1],165)):
    a_.plot(T(R),v(R)*1e4,color=C['ref'],lw=1.6,label=r'reference $m\leq28$')
    a_.plot(T(R8),v(R8)*1e4,':',color=C['y'],label=r'$m\leq8$')
    for f,lab,c in (('rk_M2_r60h.pkl','M2',C['red']),('rk_M4_r60h.pkl','M4',C['g']),('rk_N2_r60h.pkl','N2',C['o']),('rk_M_r60h.pkl','M (all slaved)',C['p'])):
        m=ld(f);a_.plot(T(m),v(m)*1e4,'--',color=c,label=lab)
    a_.set_xlim(0,tmax);a_.set_xlabel('$t$');a_.set_ylim(0,6.5)
ax[0].set_ylabel(r'$|v_{11}(y^*)|\ (\times10^{-4})$');ax[0].legend(frameon=False,fontsize=7)
ax[0].set_title(r'$60^\circ$, $a_0=5\times10^{-4}$',fontsize=8);ax[1].set_xlim(90,165);ax[1].set_title('zoom',fontsize=8)
fig.tight_layout();fig.savefig('paper2/fig_variants.pdf');plt.close()
# Fig D: reference trajectories
fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for ang in (30,45,60):
    r1,r2=refs('3e-4',ang);tw=window(r1,r2);R=[x for x in r1 if x[0]<=tw];t=T(R);c={30:C['red'],45:C['o'],60:C['g']}[ang]
    ax[0].plot(t,v(R)*1e4,color=c,label=r'$%d^\circ$'%ang);ax[1].plot(t,v(R,(0,2))*1e4,color=c)
    ax[2].plot(t,[np.sqrt(w@(x[1]-(1-y**2))**2)*1e3 for x in R],color=c)
ax[0].set_ylabel(r'$|v_{11}(y^*)|\ (\times10^{-4})$');ax[1].set_ylabel(r'$|v_{02}(y^*)|\ (\times10^{-4})$');ax[2].set_ylabel(r'$\|\bar U-U_P\|_2\ (\times10^{-3})$')
for a_ in ax:a_.set_xlabel('$t$')
ax[0].legend(frameon=False);fig.suptitle(r'Reference trajectories, $a_0=3\times10^{-4}$ (inside agreement window)',fontsize=8);fig.tight_layout();fig.savefig('paper2/fig_traj.pdf');plt.close()
# Fig E: kernel
fig,ax=plt.subplots(1,3,figsize=(7.2,2.5))
for j,(ang,f) in enumerate(((30,'resp_tr_B30b.pkl.pkl'),(45,'resp_tr_B45b.pkl.pkl'),(60,'resp_tr_B60b.pkl.pkl'))):
    r=ld(f);t=[x[0] for x in r]
    ex=np.array([x[1]['full'][0] for x in r]);ap=np.array([x[1]['full'][1]+x[1]['full'][2] for x in r]);f1=np.array([x[1]['full'][1] for x in r])
    ax[j].plot(t,ex*1e3,color=C['ref'],label='exact (eigenproblem)');ax[j].plot(t,f1*1e3,':',color=C['y'],label='first order');ax[j].plot(t,ap*1e3,'--',color=C['red'],label='first + second')
    ax[j].set_title(r'$%d^\circ$, $a_0=4\times10^{-4}$'%ang,fontsize=8);ax[j].set_xlabel('$t$')
ax[0].set_ylabel(r'$\Delta\lambda_{\rm full}\ (\times10^{-3})$');ax[0].legend(frameon=False,fontsize=7)
fig.tight_layout();fig.savefig('paper2/fig_kernel.pdf');plt.close()
print('ok')
