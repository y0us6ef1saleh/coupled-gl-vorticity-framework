import numpy as np, sys, time
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from wnl6 import KolmG
from wnl5 import expand, sym
from floq3d import State2D
Re = float(sys.argv[1]); T = float(sys.argv[2]); dt = float(sys.argv[3]); k = 0.5; a0 = 1e-3
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:4.0f}s]", *a, flush=True)

# ---- tables s(R) (growth rate of mode on unit Kolmogorov flow) and kappa(R) (vorticity-flux coefficient) ----
mP = KolmG(k, [(1, 1.0)], 1, 24); idx = mP.sector(1)
def mode(R):
    A = mP.A(R)[np.ix_(idx, idx)]; w, V = np.linalg.eig(A); j = np.argmax(w.real); v = V[:, j]
    phi = np.zeros((mP.np_, mP.nq), complex); phi[mP.P+1] = v; phi[mP.P-1] = np.conj(v)[::-1]
    u = mP.phys(1j*mP.q[None, :]*phi).real; vv = mP.phys(-1j*mP.kx[:, None]*phi).real
    sc = 1/np.max(np.sqrt(u**2+vv**2)); phi *= sc
    vp = mP.phys(-1j*mP.kx[:, None]*phi).real; wp = mP.phys(mP.K2*phi).real
    Phi = np.fft.fft(np.mean(vp*wp, axis=0))/vp.shape[1]
    return w[j].real, 2*Phi[1].imag
Rg = np.geomspace(0.05, Re+1.0, 500); tab = np.array([mode(R) for R in Rg])
s_of = CubicSpline(Rg, tab[:, 0]); kap_of = CubicSpline(Rg, tab[:, 1])
Rc = 2.048901; kc = float(kap_of(Rc)); log(f"tables ready. s(Re)={float(s_of(Re)):.5f} kappa(Rc)={kc:.5f}")

# ---- reduced closed model ----
def ode(kfun):
    def f(t, y):
        U0, a = y; R = max(Re*U0, 0.05)
        return [(1-U0)/Re - kfun(R)*a*a, U0*float(s_of(R))*a]
    return f
ts = np.arange(0, T+1e-9, 10.0)
def hit_zero(t, y): return y[0]
hit_zero.terminal = True; hit_zero.direction = -1
solA = solve_ivp(ode(lambda R: float(kap_of(R))), [0, T], [1.0, a0], t_eval=ts, rtol=1e-9, atol=1e-12, method='LSODA', events=hit_zero)
solB = solve_ivp(ode(lambda R: kc), [0, T], [1.0, a0], t_eval=ts, rtol=1e-9, atol=1e-12, method='LSODA', events=hit_zero)
for nm, sol in (("kappa(R)", solA), ("kappa const", solB)):
    if len(sol.t_events[0]): log(f"ODE ({nm}): U0 reaches 0 at t={sol.t_events[0][0]:.1f} (mean flow fully depleted) -> model invalid beyond")
def col(sol, i, j): return f"{sol.y[j][i]:.4f}" if i < sol.y.shape[1] else "  --  "
a_qs = np.sqrt((Re-Rc)/(kc*Re**2)); log(f"quasi-static closed form a_sat={a_qs:.5f}, U0_sat={Rc/Re:.5f}")

# ---- full spectral Navier-Stokes (2D, P=4,Q=24) ----
r = expand(k, 4, 24); st = State2D(k, 4, 24); m = st.m
Amat = m.A(Re)
def rhs(psi): return (Amat @ psi.ravel() + m.quad(psi).ravel()).reshape(psi.shape)
def fund_amp(h):
    f = np.zeros_like(h); f[m.P+1] = h[m.P+1]; f[m.P-1] = h[m.P-1]
    return np.max(np.sqrt(m.phys(1j*m.q[None, :]*f).real**2 + m.phys(-1j*m.kx[:, None]*f).real**2))
psi = a0*r['phi1']; nsteps = int(round(T/dt)); rec = int(round(1.0/dt)); series = []
for n in range(nsteps+1):
    if n % rec == 0:
        series.append((n*dt, 1-2*psi[m.P, m.Q+1].real, fund_amp(psi)))
    k1 = rhs(psi); k2 = rhs(psi+0.5*dt*k1); k3 = rhs(psi+0.5*dt*k2); k4 = rhs(psi+dt*k3)
    psi = psi + dt/6*(k1+2*k2+2*k3+k4)
    if n % 50 == 0: psi = sym(m, psi)
    if n % int(round(25/dt)) == 0 and n > 0: log(f"DNS t={n*dt:.0f} a={series[-1][2]:.4f} U0={series[-1][1]:.4f}")
S = np.array(series)
print(f"\nRe={Re}:   t   | DNS: U0     a      | closed ODE (kappa(R)): U0     a   | ODE (kappa const): U0    a")
for i, t in enumerate(ts):
    j = int(round(t)); 
    print(f"  {t:5.0f} | {S[j,1]:.4f} {S[j,2]:.4f} | {col(solA,i,0)} {col(solA,i,1)} | {col(solB,i,0)} {col(solB,i,1)}", flush=True)
print(f"peak a: DNS {S[:,2].max():.4f} at t={S[S[:,2].argmax(),0]:.0f};   min U0 DNS {S[:,1].min():.4f} at t={S[S[:,1].argmin(),0]:.0f}")
print(f"final: DNS a={S[-1,2]:.4f} U0={S[-1,1]:.4f}   | closed form a={a_qs:.4f} U0={Rc/Re:.4f}")
