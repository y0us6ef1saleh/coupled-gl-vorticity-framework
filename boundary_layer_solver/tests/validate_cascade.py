"""Checks of tool/cascade.py (periodic Hess-Smith cascade panel method). All are internal-consistency checks; NO comparison with published cascade data was made.
 1  large pitch -> isolated airfoil (scripts/airfoil_stage1/panel.py): max |Vt| difference < 5e-4 (NACA 0012, alpha 0, 4, -3 deg)
 2  independent explicit image sum (k=-600..600, k=0 analytic): normal velocity on the surface < 2e-3 for three cascades
 3  circulation = gap*(V1y - V2y) (momentum), axial-velocity continuity V2/V1 = cos(a1)/cos(a2) within 0.5%, Kutta (equal TE speeds)
 4  design_cascade reaches the requested outlet angle (potential flow) to 1e-2 deg"""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tool'))
import cascade as C
ok = True
def chk(n, c, m=''):
    global ok; ok &= bool(c); print(('PASS ' if c else 'FAIL ')+n+'  '+m)
X, Y = C.PN.naca4('0012', n=200)
for al in (0.0, 4.0, -3.0):
    r0 = C.PN.solve(X, Y, al); r = C.cascade_flow(X, Y, 60.0, 0.0, Ux=math.cos(math.radians(al)), Uy=math.sin(math.radians(al)))
    d = np.abs(r['Vt']*r['V1']-r0['Vt']).max(); chk('large pitch == isolated, alpha=%g' % al, d < 5e-4, 'max diff %.2e' % d)
Xb, Yb = C.blade_coordinates(40, 0.10)
for gap, stag, a1 in ((1.0, 30.0, 50.0), (0.7, 30.0, 50.0), (0.5, 45.0, 60.0)):
    res = C.cascade_flow(Xb, Yb, gap, stag, inlet_angle_deg=a1); P = res['panel']; N = len(P['l']); l = P['l']; sg = P['sigma']; g = P['gamma_per_len']
    X_, Y_ = P['X'], P['Y']; dx = np.diff(X_); dy = np.diff(Y_); zm = P['xm']+1j*P['ym']
    Pi = C._ccw_periodic(X_, Y_, gap, res['U'], periodic=False, keep=True)
    V = res['U'][None, :]+np.einsum('ijc,j->ic', Pi['Vs'], sg)+np.einsum('ijc,j->ic', Pi['Vv'], np.full(N, g))
    K = 600; W = np.zeros(N, complex); Wv = np.zeros(N, complex); ks = np.r_[np.arange(-K, 0), np.arange(1, K+1)][:, None]
    for j in range(N):
        for q in range(len(C._GX)):
            s_ = 0.5*(C._GX[q]+1); zq = (X_[j]+s_*dx[j])+1j*(Y_[j]+s_*dy[j]); u = zm[None, :]-zq-1j*gap*ks
            Ks = (1/u).sum(0)/(2*np.pi); W += 0.5*C._GW[q]*l[j]*sg[j]*Ks; Wv += 0.5*C._GW[q]*l[j]*g*Ks
    V = V+np.c_[W.real+Wv.imag, -W.imag+Wv.real]; vn = np.abs((V*P['nout']).sum(1)).max()
    chk('image-sum normal velocity gap=%.1f stagger=%g' % (gap, stag), vn < 2e-3, 'max %.2e' % vn)
    a_in, a_out = math.radians(res['inlet_angle_deg']), math.radians(res['outlet_angle_deg'])
    V1y, V2y = res['V1']*math.sin(a_in), res['V2']*math.sin(a_out)
    chk('circulation = gap*(V1y-V2y)', abs(abs(res['circulation'])-gap*abs(V1y-V2y)/res['V1']) < 1e-4, '%.5f vs %.5f' % (abs(res['circulation']), gap*abs(V1y-V2y)/res['V1']))
    chk('axial continuity V2/V1 = cos a1/cos a2', abs(res['V2_over_V1']/(math.cos(a_in)/math.cos(a_out))-1) < 5e-3, '%.4f vs %.4f' % (res['V2_over_V1'], math.cos(a_in)/math.cos(a_out)))
    chk('Kutta (TE speeds equal)', abs(abs(res['Vt_ccw'][0])-abs(res['Vt_ccw'][-1])) < 5e-3, '%.4f %.4f' % (res['Vt_ccw'][0], res['Vt_ccw'][-1]))
d = C.design_cascade(30.6, -70.0, 0.6); r = C.cascade_flow(d['X'], d['Y'], 0.6, d['stagger_deg'], inlet_angle_deg=30.6)
chk('design_cascade outlet angle', abs(r['outlet_angle_deg']+70.0) < 1e-2, 'out %.4f deg, camber %.1f deg' % (r['outlet_angle_deg'], d['camber_deg']))
print('ALL PASS' if ok else 'SOME FAIL'); sys.exit(0 if ok else 1)
