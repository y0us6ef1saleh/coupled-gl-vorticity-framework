"""Streamlit interface: (1) the closed 2-D amplitude-vorticity system of the paper, (2) the wing/blade transition tool.
Run locally:  streamlit run app.py"""
import os, time, tempfile
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_logic as L

st.set_page_config(page_title="Coupled GL–vorticity framework", layout="wide")
st.title("Coupled Ginzburg–Landau–vorticity framework")
st.caption("إطار نموذج السعة–الدوامية: الصيغة المغلقة ثنائية الأبعاد، وأداة الانتقال للجناح والريشة · "
           "Code and paper: https://github.com/y0us6ef1saleh/coupled-gl-vorticity-framework")

tab1, tab2, tab3, tab4 = st.tabs(["2D closed system (paper §2)", "Wing / blade transition tool", "What is verified", "Turbine stage (meanline)"])

# ---------------------------------------------------------------------------------------------------- tab 1
with tab1:
    st.markdown(
        "Kolmogorov flow $U=\\sin y$, wave of wavenumber $k$. Closed pair: "
        "$\\dot U_0=(1-U_0)/Re-\\kappa(R)\\,a^2,\\ \\dot a=U_0\\,s(R)\\,a,\\ R=Re\\,U_0$. "
        "Near threshold: $\\beta_0=\\sigma'\\kappa R_c^2$, $\\eta=2\\sigma'\\kappa^2R_c^3$; at saturation "
        "$U_0^*=R_c/Re$, $a_*^2=(Re-R_c)/(\\kappa Re^2)$.")
    c1, c2 = st.columns([1, 3])
    with c1:
        k = st.slider("wavenumber k", 0.2, 0.9, 0.5, 0.05)
        remax = st.slider("max Re / R_c", 1.2, 4.0, 3.0, 0.1)
        go = st.button("Compute", type="primary")
    if go or "r2d" in st.session_state and st.session_state.get("r2d_k") == k:
        if go:
            with st.spinner("solving the linear eigenproblem…"):
                try:
                    st.session_state["r2d"] = L.closed2d(float(k)); st.session_state["r2d_k"] = k
                except Exception as e:
                    st.error("computation failed: %r" % (e,)); st.stop()
        r = st.session_state["r2d"]
        with c1:
            st.metric("R_c", "%.4f" % r["Rc"]); st.metric("κ(R_c)", "%.4f" % r["kappa"]); st.metric("σ′", "%.4f" % r["sigma_p"])
            st.metric("β₀ = σ′κR_c²", "%.4f" % r["beta0"]); st.metric("η = 2σ′κ²R_c³", "%.4f" % r["eta"])
            st.metric("peak a² = 1/(4κR_c) at Re = 2R_c", "%.3f at %.2f" % (1 / (4 * r["kappa"] * r["Rc"]), 2 * r["Rc"]))
        Re = np.linspace(r["Rc"] * 1.001, r["Rc"] * remax, 300)
        a, U0 = L.saturation_curve(r["Rc"], r["kappa"], Re); aq = L.landau_quartic_a(r["Rc"], r["R2"], r["R4"], Re)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        ax[0].plot(Re, a, label="closed system"); ax[0].plot(Re, aq, "--", label="cubic–quintic truncation")
        ax[0].set_xlabel("Re"); ax[0].set_ylabel("saturated amplitude a"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].plot(Re, U0); ax[1].set_xlabel("Re"); ax[1].set_ylabel("mean flow U0 = R_c/Re"); ax[1].grid(alpha=.3)
        with c2:
            st.pyplot(fig)
            st.caption("The closed saturation has a maximum at Re = 2R_c; the cubic–quintic truncation does not. "
                       "Checked against the full 2D equations at k=0.5 for Re=2.2 and 2.5 (about 2% in a); other Re and k were not.")
    else:
        with c2:
            st.info("Choose k and press Compute (takes about a second).")

# ---------------------------------------------------------------------------------------------------- tab 2
with tab2:
    st.warning("Indicator tool. Transition from the e^N method needs a calibrated N_crit; swept-wing crossflow results are NOT validated "
               "against published data (see the verification tab). Laminar-separation warnings in the report must be respected.")
    mode = st.radio("Case", ["NACA 4-digit airfoil", "Airfoil coordinates (Selig format)", "View a stored example report"], horizontal=True)
    if mode == "View a stored example report":
        name = st.selectbox("example", L.list_examples())
        rep = L.example_report(name)
        st.code(rep if rep else "no stored report for this example", language="text")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            if mode.startswith("NACA"):
                naca = st.text_input("NACA digits", "0012"); upl = None
            else:
                upl = st.file_uploader("coordinates (.dat, Selig order, two columns x y)", type=["dat", "txt"]); naca = None
            alpha = st.number_input("angle of attack α (deg)", -10.0, 15.0, 0.0, 0.5)
        with c2:
            Re_c = st.number_input("chord Reynolds number Re_c", 1e5, 3e7, 3e6, format="%.3e")
            sweep = st.number_input("sweep Λ (deg; > 0 adds crossflow, slow)", 0.0, 60.0, 0.0, 5.0)
        with c3:
            Ncrit = st.number_input("N_crit", 1.0, 15.0, 9.0, 0.1)
            resolution = st.selectbox("resolution", ["fast", "nominal"], help="fast ≈ minutes; swept cases take 15–30 min")
        if st.button("Run", type="primary"):
            wd = tempfile.mkdtemp(prefix="wingblade_")
            try:
                if naca is not None:
                    case = L.build_case("naca", naca=naca.strip(), alpha=alpha, Re_c=Re_c, sweep=sweep, N_crit=Ncrit, resolution=resolution)
                else:
                    if upl is None:
                        st.error("upload a coordinates file first"); st.stop()
                    cf = os.path.join(wd, "coords.dat"); open(cf, "wb").write(upl.getvalue())
                    case = L.build_case("coords", coords_file=cf, alpha=alpha, Re_c=Re_c, sweep=sweep, N_crit=Ncrit, resolution=resolution)
                proc, out, log = L.start_run(case, wd)
                st.session_state["run"] = dict(proc=proc, out=out, log=log, t0=time.time())
            except Exception as e:
                st.error("could not start: %r" % (e,))
        run = st.session_state.get("run")
        if run:
            rc = run["proc"].poll(); el = time.time() - run["t0"]
            if rc is None:
                st.info("running… %d s elapsed (the page refreshes by itself)" % el)
                time.sleep(3); st.rerun()
            elif rc != 0:
                st.error("the run FAILED (exit %d). Last lines of its log:" % rc)
                st.code("\n".join(open(run["log"]).read().strip().splitlines()[-12:]), language="text")
            else:
                res, rep = L.read_result(run["out"])
                m1, m2 = st.columns(2)
                _ts = L.transition_summary(res, run["out"])
                m1.metric("transition x/c (TS, at N_crit)", _ts["transition_x_over_c_TS"].split(" (")[0]); m2.metric("transition s/c (arc length)", _ts["transition_s_over_c_TS"].split(" (")[0])
                if "(" in _ts["transition_x_over_c_TS"]: st.info("Transition " + _ts["transition_x_over_c_TS"])
                env = L.envelope(run["out"])
                if env is not None:
                    fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(env[0], env[1]); ax.axhline(Ncrit, ls="--", c="k", lw=.8)
                    ax.set_xlabel("s/c"); ax.set_ylabel("N (TS envelope)"); ax.grid(alpha=.3); st.pyplot(fig)
                st.code(rep, language="text")

# ---------------------------------------------------------------------------------------------------- tab 3
with tab3:
    st.markdown("""
**Verified**
- 2D closed system: coefficients κ, σ′, R_c, β₀, η recomputed from the linear eigenproblem for k = 0.3–0.8 (table in the paper); saturated amplitude within about 2% of the full 2D equations at Re = 2.2 and 2.5 (one resolution).
- NACA 0012 at α = 0: x/c(N = 8.14) = 0.3511 against 0.349 (Halila et al., LST); the tool's self-test and 11 validation tests pass.

**Not verified / not established**
- Swept-wing crossflow transition against published data: the nonlinear PSE with one amplitude constant and a wavelength scan reproduced 1 of 5 transition locations of the ASU NLF(2)-0415 experiment within 10%.
- The closure C2 was computed in 3D only for a Görtler vortex on a frozen Falkner–Skan profile.
- No claim is made about regularity of the 3D Navier–Stokes equations.
""")

with tab4:
    L.turbine_ui(st, plt, L)
