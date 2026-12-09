"""Build the swept-wing base flow of the ASU alpha=-4 deg liner case exactly as run_swept.py does (Cp csv, real arclength): returns bl, Ws, sq.
usage: from build_base_cf import build; bl,Ws,sq=build(csv,Re_arg,sweep=45)"""
import os,numpy as np
from scipy.interpolate import UnivariateSpline
from panel import load_coords
from blsolver.bl import BL
from blsolver.swept import march_W
def build(csv,Rec,sweep=45.0,coords=None,stagx=0.0039,NB=70,xend_sc=0.8,dx=0.5):
    coords=coords or os.environ['COORDS']
    d=np.genfromtxt(csv,delimiter=',',names=True);xc=d['x_over_c'];cp=d['Cp_upper']
    Xc,Yc=load_coords(coords);iLE=int(np.argmin(Xc));Xu,Yu=Xc[iLE:],Yc[iLE:];Su=np.r_[0,np.cumsum(np.hypot(np.diff(Xu),np.diff(Yu)))]
    sx=np.interp(xc,Xu,Su)-np.interp(stagx,Xu,Su);Ue_t=np.sqrt(np.maximum(1-cp,1e-6));s1=sx[0]
    f=np.linspace(0.25,0.75,3);rise=np.sin(0.5*np.pi*f);s=np.r_[0,s1*f,sx];Ue=np.r_[0,Ue_t[0]*rise,Ue_t]
    spl=UnivariateSpline(s,Ue,s=len(s)*(3e-3)**2,k=4);sq=np.sqrt(Rec)
    Uef=lambda x:spl(x/sq);dUef=lambda x:spl.derivative()(x/sq)/sq
    bl=BL(sq,Uef,dUef,xend=xend_sc*sq,dx=dx,N=NB,x0=0.004*sq);Ws=march_W(bl,np.tan(np.radians(sweep)))
    return bl,Ws,sq
