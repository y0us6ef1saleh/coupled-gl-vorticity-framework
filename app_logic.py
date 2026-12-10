"""Logic behind app.py (kept free of Streamlit so it can be tested on its own)."""
import os, sys, json, subprocess, tempfile, time
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPER_CODE = os.path.join(ROOT, "paper_code")
TOOL = os.path.join(ROOT, "boundary_layer_solver", "tool", "wingblade.py")
EXAMPLES = os.path.join(ROOT, "boundary_layer_solver", "tool", "examples")
EXAMPLE_OUT = os.path.join(ROOT, "boundary_layer_solver", "tool", "example_outputs")


# ------------------------------------------------------------------ 2-D closed system (paper Section 2)
def closed2d(k, Q=24):
    """Kolmogorov flow U = sin y, wavenumber k: Re_c, kappa(Re_c), sigma' = ds/dRe at Re_c and the closed coefficients
    R2 = kappa Re_c^2, R4 = 2 kappa^2 Re_c^3, beta0 = sigma' R2, eta = sigma' R4  (paper eq. 2d-landau)."""
    if PAPER_CODE not in sys.path:
        sys.path.insert(0, PAPER_CODE)
    from scipy.optimize import brentq
    from wnl6 import KolmG
    m = KolmG(k, [(1, 1.0)], 1, Q); idx = m.sector(1)

    def mode(R):
        A = m.A(R)[np.ix_(idx, idx)]; w, V = np.linalg.eig(A); j = np.argmax(w.real); v = V[:, j]
        phi = np.zeros((m.np_, m.nq), complex); phi[m.P + 1] = v; phi[m.P - 1] = np.conj(v)[::-1]
        u = m.phys(1j * m.q[None, :] * phi).real; vv = m.phys(-1j * m.kx[:, None] * phi).real
        phi *= 1 / np.max(np.sqrt(u ** 2 + vv ** 2))
        vp = m.phys(-1j * m.kx[:, None] * phi).real; wp = m.phys(m.K2 * phi).real
        Phi = np.fft.fft(np.mean(vp * wp, axis=0)) / vp.shape[1]
        return w[j].real, 2 * Phi[1].imag

    Rc = brentq(lambda R: mode(R)[0], 0.5, 12.0, xtol=1e-10)
    kap = mode(Rc)[1]; h = 1e-3 * Rc
    sp = (mode(Rc + h)[0] - mode(Rc - h)[0]) / (2 * h)
    R2, R4 = kap * Rc ** 2, 2 * kap ** 2 * Rc ** 3
    return dict(k=k, Rc=Rc, kappa=kap, sigma_p=sp, R2=R2, R4=R4, beta0=sp * R2, eta=sp * R4)


def saturation_curve(Rc, kappa, Re):
    """Closed saturation (paper eq. 2d-sat): a^2 = (Re-Rc)/(kappa Re^2), U0 = Rc/Re (NaN below threshold)."""
    Re = np.asarray(Re, float); ok = Re > Rc
    a2 = np.where(ok, (Re - Rc) / (kappa * Re ** 2), np.nan); U0 = np.where(ok, Rc / Re, np.nan)
    return np.sqrt(a2), U0


def landau_quartic_a(Rc, R2, R4, Re):
    """Amplitude from the cubic-quintic truncation Re - Rc = R2 a^2 + R4 a^4 (positive root)."""
    Re = np.asarray(Re, float); d = Re - Rc
    a2 = (-R2 + np.sqrt(R2 ** 2 + 4 * R4 * np.maximum(d, 0))) / (2 * R4)
    return np.where(d > 0, np.sqrt(a2), np.nan)


# ------------------------------------------------------------------ wing / blade tool
def build_case(kind, **p):
    """Case dictionaries in the format of tool/examples/*.json."""
    if kind == "naca":
        return {"name": p.get("name", "NACA %s" % p["naca"]), "type": "airfoil",
                "airfoil": {"naca": p["naca"], "alpha_deg": p["alpha"], "Re_c": p["Re_c"], "sweep_deg": p["sweep"],
                            "N_crit": p["N_crit"], "resolution": p["resolution"]}}
    if kind == "coords":
        return {"name": p.get("name", "airfoil from coordinates"), "type": "airfoil",
                "airfoil": {"coords_file": p["coords_file"], "alpha_deg": p["alpha"], "Re_c": p["Re_c"],
                            "sweep_deg": p["sweep"], "N_crit": p["N_crit"], "resolution": p["resolution"]}}
    raise ValueError(kind)


def start_run(case, workdir):
    os.makedirs(workdir, exist_ok=True)
    cpath = os.path.join(workdir, "case.json")
    json.dump(case, open(cpath, "w"))
    out = os.path.join(workdir, "out")
    log = open(os.path.join(workdir, "run.log"), "w")
    proc = subprocess.Popen([sys.executable, TOOL, "run", cpath, "--out", out], stdout=log, stderr=subprocess.STDOUT, cwd=workdir)
    return proc, out, os.path.join(workdir, "run.log")


def read_result(out):
    res = {}
    rp = os.path.join(out, "result.json")
    if os.path.isfile(rp):
        res = json.load(open(rp))
    rep = os.path.join(out, "report.txt")
    return res, (open(rep).read() if os.path.isfile(rep) else "")


def envelope(out):
    """(x/c or s/c array, N envelope) from the saved airfoil pickle, or None."""
    import pickle
    p = os.path.join(out, "airfoil_tool.pkl")
    if not os.path.isfile(p):
        return None
    d = pickle.load(open(p, "rb"))
    return np.asarray(d["xs"]) / d["sq"], np.asarray(d["env"])


def list_examples():
    return sorted(f[:-5] for f in os.listdir(EXAMPLES) if f.endswith(".json"))


def example_report(name):
    cands = [os.path.join(EXAMPLE_OUT, name + "_report.txt"), os.path.join(EXAMPLE_OUT, name + "_fast_report.txt")]
    for c in cands:
        if os.path.isfile(c):
            return open(c).read()
    return None


# ------------------------------------------------------------------------------------------------ turbine stage (meanline)
def turbine_stage_run(p, u=None):
    """p: dict as in tool/turbine_stage.py. Returns (result dict from turbine_stage.run, report text). Instant (no solver run)."""
    import sys
    tdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "boundary_layer_solver", "tool")
    if tdir not in sys.path: sys.path.insert(0, tdir)
    import turbine_stage as TS
    q = dict(p)
    if u is not None: q["u"] = u
    cfg = {"name": "turbine stage (interface)", "turbine_stage": q}
    res = TS.run(cfg)
    return res, TS.report(cfg, res)

def turbine_ui(st, plt, L):
    st.markdown("One axial stage, perfect gas, velocity triangles (textbook meanline). Gives the **actual** blade-speed ratio u/c1, efficiency, power and pressure drops, and the **optimum** u/c1 and efficiency. "
                "Not CFD; not coupled to the boundary-layer tool; phi, psi are inputs; no steam tables.")
    fluid = st.radio("Working fluid", ["perfect_gas", "steam"], horizontal=True, format_func=lambda x: "Perfect gas (constant cp, gamma)" if x == "perfect_gas" else "Steam (IAPWS-IF97, needs `iapws`)")
    a, b, c = st.columns(3)
    with a:
        T01 = st.number_input("T01 [K]", 300.0, 2000.0, 1100.0); p01 = st.number_input("p01 [kPa]", 100.0, 20000.0, 600.0) * 1e3
        p3 = st.number_input("exit static p3 [kPa]", 10.0, 20000.0, 300.0) * 1e3; mdot = st.number_input("mass flow [kg/s]", 0.01, 1000.0, 5.0)
    with b:
        gamma = st.number_input("gamma", 1.05, 1.67, 1.333); cp = st.number_input("cp [J/kg/K]", 500.0, 5000.0, 1148.0)
        alpha1 = st.number_input("nozzle angle alpha1 [deg from tangential]", 8.0, 80.0, 20.0); R = st.slider("reaction R", 0.0, 0.9, 0.5, 0.05)
    with c:
        phi = st.slider("nozzle coeff phi", 0.8, 1.0, 0.95, 0.01); psi = st.slider("rotor coeff psi", 0.7, 1.0, 0.90, 0.01)
        rpm = st.number_input("rpm", 100.0, 100000.0, 12000.0); dm = st.number_input("mean diameter [m]", 0.05, 5.0, 0.5)
    if p3 >= p01: st.error("p3 must be lower than p01"); return
    p = dict(T01=T01, p01=p01, p3=p3, mdot=mdot, gamma=gamma, cp=cp, alpha1_deg=alpha1, R=R, phi=phi, psi=psi, beta2_deg=None, rpm=rpm, d_mean=dm, fluid=fluid)
    try:
        res, rep = L.turbine_stage_run(p)
    except Exception as e:
        st.error("Could not compute: %s" % e); return
    A, O = res["actual"], res["optimum_eta_ts"]
    m = st.columns(4)
    m[0].metric("actual u/c1", "%.3f" % A["nu"], "optimum %.3f" % O["nu"]); m[1].metric("eta_ts actual", "%.3f" % A["eta_ts"], "max %.3f" % O["eta_ts"])
    m[2].metric("power actual [kW]", "%.1f" % (A["power"] / 1e3), "at optimum %.1f" % (O["power"] / 1e3)); m[3].metric("stage pressure drop [kPa]", "%.1f" % (A["dp_stage"] / 1e3), "nozzle %.1f / rotor %.1f" % (A["dp_nozzle"] / 1e3, A["dp_rotor"] / 1e3))
    import numpy as np
    nus = np.linspace(0.05, 1.3, 60); ev = [L.turbine_stage_run(p, u=n * A["c1"])[0]["actual"]["eta_ts"] for n in nus]
    fig, ax = plt.subplots(figsize=(6, 3.2)); ax.plot(nus, ev, label="eta_ts"); ax.axvline(A["nu"], ls="--", c="k", label="actual"); ax.axvline(O["nu"], ls=":", c="r", label="optimum")
    ax.set_xlabel("u/c1"); ax.set_ylabel("efficiency"); ax.grid(alpha=.3); ax.legend(); st.pyplot(fig)
    st.code(rep, language="text")
    # ---- coupling to the boundary-layer solver ------------------------------------------------------------
    st.markdown("---")
    st.markdown("**Rotor pressure-side boundary layer (Görtler check) from this operating point — runs the solver**")
    st.caption("The stage supplies Uref = w1, w2/w1, the flow turning (-> concave radius), the density (-> Re_c). The Ue(s) shape, the circular-arc radius and zero frame rotation are assumptions; "
               "the result is the validated parallel-flow Görtler *indicator*, not a transition prediction.")
    cc1, cc2 = st.columns(2)
    chord = cc1.number_input("rotor chord [m]", 0.005, 1.0, 0.05, format="%.3f")
    mu = cc2.number_input("dynamic viscosity [Pa·s]", 1e-6, 1e-3, 4.0e-5 if fluid == "perfect_gas" else 2.4e-5, format="%.2e")
    try:
        case, der = L.stage_to_blade_case(A, chord, mu)
        st.json({k: float("%.5g" % v) for k, v in der.items()})
    except Exception as e:
        st.warning(str(e)); return
    import tempfile, time
    if st.button("▶ Run solver on this rotor blade (several minutes)", type="primary"):
        wd = tempfile.mkdtemp(prefix="stage_blade_")
        proc, out, log = L.start_run(case, wd); st.session_state["stage_blade_run"] = dict(proc=proc, out=out, log=log, t0=time.time())
    run = st.session_state.get("stage_blade_run")
    if run:
        rc = run["proc"].poll()
        if rc is None:
            st.info("solver running… %d s (the page refreshes itself)" % (time.time() - run["t0"])); time.sleep(3); st.rerun()
        elif rc != 0:
            st.error("solver failed (exit %d); last log lines:" % rc); st.code("\n".join(open(run["log"]).read().strip().splitlines()[-12:]), language="text")
        else:
            rs, rp = L.read_result(run["out"])
            rows = [{"s/c": q.get("s"), "Ue/Uref": q.get("Ue"), "Re_theta": q.get("Re_theta"), "H": q.get("H"), "G_theta": q.get("G_theta")} for q in rs.get("stations", [])]
            if rows: st.dataframe(rows, hide_index=True)
            st.code(rp or "no report", language="text")


def stage_to_blade_case(A, chord, mu, name="rotor pressure side from turbine stage"):
    """Concave-wall (Goertler) case for the ROTOR pressure side derived from a meanline operating point A (dict from turbine_stage.stage).
    Assumptions (all of them estimates, none measured from a blade geometry):
      Uref = w1 (rotor inlet relative speed); Re_c = rho1*w1*chord/mu with rho1 the static density at nozzle exit;
      Ue/Uref rises (or falls) smoothly from 1 to w2/w1 over one chord: Ue = 1+(r-1) tanh(s/0.3)/tanh(1/0.3);
      concave radius from a circular-arc camber line turning the relative flow by dtheta = pi-beta1-beta2: R/c = 1/(2 sin(dtheta/2));
      frame rotation set to 0 (the machine axis is not the spanwise axis assumed by the solver's rotation term)."""
    b1, b2 = np.radians(A["beta1_deg"]), np.radians(A["beta2_deg"])
    dth = abs(np.pi - b1 - b2)
    if dth < 0.05: raise ValueError("relative flow is (almost) not turned: no concave surface to analyse")
    r = A["w2"] / A["w1"]; Re_c = A["rho1"] * A["w1"] * chord / mu
    Rc = 1.0 / (2.0 * np.sin(dth / 2.0))
    wall = {"Re_c": float(Re_c), "Ue": "1+(%.6g)*np.tanh(s/0.3)/np.tanh(1/0.3)" % (r - 1.0), "R_over_c": float(Rc),
            "rotation_Omega_c_over_Uref": 0.0, "s_start": 0.004, "s_end": 0.9, "wavelengths_over_c": [0.004, 0.008, 0.016, 0.032],
            "station_stride": 40, "non_similar_march": False}
    derived = {"Uref=w1 [m/s]": A["w1"], "w2/w1": r, "rho1 [kg/m3]": A["rho1"], "Re_c": Re_c, "turning [deg]": float(np.degrees(dth)), "R/c": float(Rc)}
    return {"name": name, "type": "concave_wall", "concave_wall": wall}, derived
