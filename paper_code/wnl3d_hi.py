import numpy as np, pickle, time, sys
from floq3d import State2D, Floq3D
from sec3d import Spec3D, sym3

k = 0.5; P = int(sys.argv[3]) if len(sys.argv) > 3 else 6; Q = int(sys.argv[4]) if len(sys.argv) > 4 else 32
beta = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
GAUGE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

st = State2D(k, P, Q); m = st.m
sols = pickle.load(open("sols2d_P6Q32.pkl", "rb")); _g = sols[20.0]
guess0 = np.zeros((2*P+1, 2*Q+1), complex); guess0[P-6:P+7, Q-32:Q+33] = _g
M_ = 3; spec = Spec3D(st, beta, M=M_, NZ=16)
np_, nq = m.np_, m.nq

def state(Re):
    psi, nf, it = st.newton(guess0.copy(), Re)
    assert nf < 1e-12, nf
    return psi

# ---------- exact secondary threshold (secant on max growth rate) ----------
def lam_at(Re):
    fl = Floq3D(st, state(Re), beta); w = np.linalg.eigvals(fl.matrix(Re))
    return w[np.argmax(w.real)].real
xs = [19.13835632]; fs = [lam_at(xs[0])]; log(f"lam at P6Q32 threshold = {fs[0]:+.3e}")
for it in range(2):
    x = xs[-1] - fs[-1]/0.00162
    xs.append(x); fs.append(lam_at(x)); log(f"newton Re={x:.8f} lam={fs[-1]:+.3e}")
    if abs(fs[-1]) < 2e-7: break
Re_s = xs[-1]; h = 0.25

# ---------- states, Floquet objects, matrices ----------
psi = {0: state(Re_s), 1: state(Re_s+h), -1: state(Re_s-h)}
fl = {}
for mm in (0, 1, 2, 3): fl[(0, mm)] = Floq3D(st, psi[0], mm*beta)
for sg in (1, -1):
    for mm in (0, 1, 2): fl[(sg, mm)] = Floq3D(st, psi[sg], mm*beta)
Mat = {mm: fl[(0, mm)].matrix(Re_s) for mm in (0, 1, 2, 3)}
log("matrices built, n =", Mat[1].shape[0])

def Lap(fo, Re, c):
    zz = np.concatenate([fo.zeromode.ravel(), fo.zeromode.ravel()])
    c = c.copy(); c[zz] = 0
    r = fo.apply(c, Re); r[zz] = 0
    return r
def L1(mm, c):  return (Lap(fl[(1, mm)], Re_s+h, c) - Lap(fl[(-1, mm)], Re_s-h, c))/(2*h)
def L2(mm, c):  return (Lap(fl[(1, mm)], Re_s+h, c) + Lap(fl[(-1, mm)], Re_s-h, c) - 2*Lap(fl[(0, mm)], Re_s, c))/(2*h*h)

def svd_solve(mm, rhs, tol=1e-6, name=""):
    U, S, Vh = np.linalg.svd(Mat[mm])
    nul = S < tol
    resid = [abs(np.vdot(U[:, i], rhs)) for i in np.where(nul)[0]]
    c = U.conj().T @ rhs; c[nul] = 0
    x = Vh.conj().T @ (c/np.where(nul, 1, S))
    log(f"  solve sector {mm} {name}: nullity={nul.sum()} min sv={S[-1]:.1e} solvability |U^H rhs| on null = {['%.1e'%r for r in resid]}  |rhs|={np.linalg.norm(rhs):.2e}")
    return x, Vh[nul]

def fill(u):
    u = u.copy()
    for mm in range(1, M_+1): u[M_-mm] = np.conj(u[M_+mm][::-1, ::-1, :])
    u[M_] = 0.5*(u[M_] + np.conj(u[M_][::-1, ::-1, :]))
    return u
tc = lambda mm, hs: spec.to_coef(fl[(0, mm)], hs)
fc = lambda mm, c: spec.from_coef(fl[(0, mm)], c)
zero = lambda: np.zeros((2*M_+1, np_, nq, 3), complex)

# ---------- order 1 ----------
w, V = np.linalg.eig(Mat[1]); j = np.argmax(w.real); v = V[:, j]
wl, Ul = np.linalg.eig(Mat[1].conj().T); u = Ul[:, np.argmax(wl.real)]
log(f"Re_s={Re_s:.8f} beta={beta}  lam={w[j]:.2e}  next eigs: {np.sort(w.real)[-3:-1]}")
W1 = zero(); W1[M_+1] = fc(1, v); W1 = fill(W1)
mag = np.sqrt(sum(spec.phys(W1[..., i]).real**2 for i in range(3))).max()
imag = max(abs(spec.phys(W1[..., i]).imag).max() for i in range(3))
v = v/mag; W1 = W1/mag; u = u/np.conj(np.vdot(u, v))
proj = lambda c: np.vdot(u, c)
log(f"w1 normalised: max|w1|=1 (was {mag:.3e}), phys imag part {imag:.1e}")

# V1: Spec3D vs Floq3D consistency
Us0 = spec.base_field(psi[0] + m.pb)
r = spec.Aop(Re_s, Us0, W1)
d1 = np.linalg.norm(tc(1, r[M_+1]) - w[j]*v)/np.linalg.norm(v)
other = max(np.linalg.norm(r[M_+mm]) for mm in (0, 2, 3))
log(f"V1 check Spec3D.Aop vs Floq3D eigen: rel diff {d1:.1e}; leakage to other sectors {other:.1e}")

# ---------- order 2 ----------
Q2 = -spec.quad(W1)
log("order2 rhs norms by mode:", [f"{mm}:{np.linalg.norm(Q2[M_+mm]):.2e}" for mm in range(-3, 4)])
x0, null0 = svd_solve(0, tc(0, Q2[M_]), name="(order2)")
psit = psi[0] + m.pb
htr = np.zeros((np_, nq, 3), complex)
htr[..., 0] = -(m.kx[:, None]*m.q[None, :])*psit
htr[..., 1] = (m.kx[:, None]**2)*psit
ctr = tc(0, htr)
log(f"  translation null vector: |L ctr|={np.linalg.norm(Mat[0] @ ctr):.1e} |ctr|={np.linalg.norm(ctr):.3f}")
x0 = x0 + GAUGE*ctr
x2, _ = svd_solve(2, tc(2, Q2[M_+2]), name="(order2)")
W2 = zero(); W2[M_] = fc(0, x0); W2[M_+2] = fc(2, x2); W2 = fill(W2)

# ---------- order 3: R2 ----------
c3 = spec.conv(W1, W2)
L1v = L1(1, v)
dl = proj(L1v)
c3_1 = tc(1, c3[M_+1])
R2 = -proj(c3_1)/dl
log(f"dlambda/dRe = {dl:.6f}   R2' = {R2:.6f}")
x3, _ = svd_solve(1, -(R2*L1v + c3_1), name="(order3)")
x3 = x3 - proj(x3)*v
x33, _ = svd_solve(3, -tc(3, c3[M_+3]), name="(order3)")
W3 = zero(); W3[M_+1] = fc(1, x3); W3[M_+3] = fc(3, x33); W3 = fill(W3)

# ---------- order 4 ----------
N4 = spec.quad(W2) + spec.conv(W1, W3)
c20 = tc(0, W2[M_]); c22 = tc(2, W2[M_+2])
r40 = -(R2*L1(0, c20) + tc(0, N4[M_])); r42 = -(R2*L1(2, c22) + tc(2, N4[M_+2]))
y0, _ = svd_solve(0, r40, name="(order4)"); y2, _ = svd_solve(2, r42, name="(order4)")
W4 = zero(); W4[M_] = fc(0, y0); W4[M_+2] = fc(2, y2); W4 = fill(W4)

# ---------- order 5: R4 ----------
N5 = spec.conv(W1, W4) + spec.conv(W2, W3)
t5 = R2*L1(1, x3) + R2**2*L2(1, v) + tc(1, N5[M_+1])
R4 = -proj(t5)/dl
log(f"R4' = {R4:.6f}   (imag parts: {abs(R2.imag):.1e}, {abs(R4.imag):.1e})   R4'/R2' = {(R4/R2).real:.5f}")
R2 = R2.real; R4 = R4.real

# ---------- verification: projected residual scaling ----------
def resid(a, r4):
    Re_a = Re_s + R2*a**2 + r4*a**4
    psia = state(Re_a); Usa = spec.base_field(psia + m.pb)
    wA = a*W1 + a**2*W2 + a**3*W3 + a**4*W4
    F = spec.Aop(Re_a, Usa, wA) + spec.quad(wA)
    return abs(proj(tc(1, F[M_+1])))
avals = [0.4, 0.2, 0.1]
rA = [resid(a, R4) for a in avals]; rB = [resid(a, 0.0) for a in avals]
for a, x, y in zip(avals, rA, rB): log(f"a={a}: |l.F| with R4 = {x:.3e}   with R4=0: {y:.3e}")
log(f"observed exponents (with R4): {np.log(rA[0]/rA[1])/np.log(2):.2f}, {np.log(rA[1]/rA[2])/np.log(2):.2f}   (R4=0): {np.log(rB[0]/rB[1])/np.log(2):.2f}, {np.log(rB[1]/rB[2])/np.log(2):.2f}")

# ---------- closure diagnostics ----------
Kk = np.stack([spec.kx, spec.ky, spec.kz], -1)
om = 1j*np.cross(Kk, W1)
E1 = np.sum(abs(om)**2).real
Es = np.sum(abs(m.K2*(psi[0] + m.pb))**2).real
Eb = 0.5
omp = [spec.phys(om[..., i]).real for i in range(3)]
f0 = fl[(0, 1)]
Sxx, Syy, Sxy = f0.Ux[:, :, None], f0.Vy[:, :, None], 0.5*(f0.Uy + f0.Vx)[:, :, None]
stretch = np.mean(Sxx*omp[0]**2 + Syy*omp[1]**2 + 2*Sxy*omp[0]*omp[1])
log(f"E1=<|w1 vorticity|^2>={E1:.5f}  Es(2D state)={Es:.5f}  Eb=0.5   stretching <w1.S.w1>/E1={stretch/E1:+.4f}")
r_b = R4/(R2*E1/Eb); r_s = R4/(R2*E1/Es)
log(f"RESULT beta={beta} gauge={GAUGE} Re_s={Re_s:.6f} R2'={R2:.6f} R4'={R4:.6f} R4'/R2'={R4/R2:.5f}  r(Eb)={r_b:.4f}  r(Es)={r_s:.4f}   [2D value r~1.96]")
pickle.dump(dict(Re_s=Re_s, beta=beta, R2=R2, R4=R4, E1=E1, Es=Es, stretch=stretch/E1), open(f"res3d_b{beta}_g{GAUGE}_P{P}Q{Q}.pkl", "wb"))
