import numpy as np, time
from wnl5 import expand
from floq3d import State2D
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)
k = 0.5; P, Q = 6, 32
r = expand(k, P, Q); m = r['m']; phi1, psi2, u, v, den = r['phi1'], r['psi2'], r['u'], r['v'], r['sigma']
log(f"threshold Re_c={r['Rec']:.5f}  R2={r['R2']:.5f}")
# --- (a) vorticity-flux of the fundamental per unit a^2, Fourier in y
def yfft(f): return np.fft.fft(np.mean(f, axis=0))/f.shape[1]
vp = m.phys(-1j*m.kx[:, None]*phi1).real; wp = m.phys(m.K2*phi1).real
Phi = yfft(vp*wp)
idx = lambda q: q % m.NY
log("Phi_q = <v'w'>_q / a^2 :", {q: complex(np.round(Phi[idx(q)], 5)) for q in (0, 1, 2, 3, 4, 6)})
# --- (b) mean-flow response of Reynolds-stress forcing: psi2 mean sector, Omega_q = q^2 psi_q
Om = {q: (q**2)*psi2[m.P, m.Q+q] for q in (2, 4, 6)}
log("mean vorticity distortion per a^2 Omega_q:", {q: complex(np.round(Om[q], 5)) for q in Om})
chk = {q: (-(q**2)*Om[q]/r['Rec']) - (1j*q*Phi[idx(q)]) for q in (2, 4, 6)}
log("balance (1/Re)Omega''=d_y<v'w'> residual:", {q: float(abs(chk[q])) for q in chk}, " (scale", float(abs(1j*2*Phi[idx(2)])), ")")
# --- (c) growth-rate functional G_q = l^H B(e_q, phi1)  (effect of a mean-flow perturbation on the mode)
from wnl import Kolm
def Bmean(h0, phi):  # linearised advection of phi by mean perturbation h0, (jac(h0,phi)+jac(phi,h0))*Kinv
    return (m.jac(h0, phi) + m.jac(phi, h0))*m.Kinv
sec1 = m.sector(1)
G = {}
for q in (2, 4, 6):
    h0 = np.zeros((m.np_, m.nq), complex); h0[m.P, m.Q+q] = 0.5; h0[m.P, m.Q-q] = 0.5     # psi_bar = cos(q y)
    G[q] = np.vdot(u, Bmean(h0, phi1).ravel()[sec1])
log("G_q = l^H B(cos qy, phi1):", {q: complex(np.round(G[q], 5)) for q in G})
mean_psi2 = {q: psi2[m.P, m.Q+q] + psi2[m.P, m.Q-q] for q in (2, 4, 6)}     # coefficient of cos(qy)
chain = -sum(G[q]*mean_psi2[q] for q in G)/den
full_mean = -np.vdot(u, Bmean(np.where((np.arange(m.np_) == m.P)[:, None], psi2, 0), phi1).ravel()[sec1])/den
log(f"R2 from mean-flow chain (q=2,4,6 only) = {chain.real:.5f};  with all mean modes = {full_mean.real:.5f};  earlier decomposition gave 1.04697")
# --- (d) amplitude equation derived from the chain: sigma'(Re-Re_c)a^2-structure
log(f"dlambda/dRe = {den:.6f}")
