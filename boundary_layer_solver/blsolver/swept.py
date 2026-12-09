"""Spanwise velocity W(x,y) of an infinite swept wing boundary layer (independence principle): U W_x + V W_y = W_yy/Re0,
W(0)=0, W(top)=We (constant), with U,V the chordwise (normal-to-leading-edge) boundary layer of a BL object.
Start profile: swept Falkner-Skan similarity, g'' + f g' = 0 (g(0)=0, g(inf)=1) with the BL start m0."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from .bl import fs_profile

def start_W(bl, We):
    m = bl.m0; sol = fs_profile(m); eta_g = np.linspace(0, 40, 4001); f = sol.sol(eta_g)[0]
    Fint = cumulative_trapezoid(f, eta_g, initial=0); gp = np.exp(-Fint); g = cumulative_trapezoid(gp, eta_g, initial=0); g /= g[-1]
    eta = np.sqrt((m+1)/2*bl.Re0/bl.x0)*bl.grid.y
    return We*np.interp(np.minimum(eta, 40.0), eta_g, g)

def march_W(bl, We):
    g = bl.grid; D = g.D; D2 = D@D; n = bl.nb; dx = bl.dx; Re0 = bl.Re0; I = np.eye(n)
    Ws = [start_W(bl, We)]
    for i in range(1, len(bl.xs)):
        U = bl.Us[i]; V = bl.Vs[i]
        if i == 1: a = 1/dx; rhs = U*Ws[-1]/dx
        else: a = 1.5/dx; rhs = U*(2*Ws[-1]-0.5*Ws[-2])/dx
        M = a*np.diag(U)+np.diag(V)@D-D2/Re0
        rhs = rhs.copy(); M[0] = 0; M[0, 0] = 1; rhs[0] = 0; M[-1] = 0; M[-1, -1] = 1; rhs[-1] = We
        Ws.append(np.linalg.solve(M, rhs))
    return Ws
