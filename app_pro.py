"""Independent professional Streamlit UI.
Run from repository root: streamlit run app_pro.py
Uses existing app_logic.py and boundary_layer_solver/tool/wingblade.py.
"""
import os, sys, json, time, tempfile, subprocess
import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import app_logic as L

st.set_page_config(page_title="GL–Vorticity Simulation Suite", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
.stApp{background:#0b1220;color:#e5edf7}
[data-testid="stHeader"]{background:rgba(11,18,32,.94)}
[data-testid="stSidebar"]{background:#111c2d;border-right:1px solid #26364c}
.block-container{padding-top:1.5rem;max-width:1500px}
h1,h2,h3{color:#edf5ff!important}
p,label{color:#c5d2e2}
div[data-testid="stMetric"]{background:#142238;border:1px solid #2a3c55;padding:14px;border-radius:12px}
div[data-testid="stMetricLabel"]{color:#91a8c2}
div[data-testid="stMetricValue"]{color:#f3f8ff}
.stButton>button[kind="primary"]{background:#1686c9;border:1px solid #279ee4;color:white;border-radius:8px;font-weight:650}
.stButton>button{border-radius:8px}
div[data-testid="stExpander"]{background:#111e30;border:1px solid #2a3c55;border-radius:10px}
.topline{height:3px;background:linear-gradient(90deg,#1686c9,#35c6bd,#24354b);border-radius:5px;margin:10px 0 22px}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ GL–Vorticity Simulation Suite")
st.caption("Physics-based reduced-order modelling · Boundary-layer stability · Turbine-blade analysis")
st.markdown('<div class="topline"></div>', unsafe_allow_html=True)

def axes_style(ax):
    ax.set_facecolor("#111e30")
    ax.tick_params(colors="#b9c9da")
    ax.xaxis.label.set_color("#c5d2e2"); ax.yaxis.label.set_color("#c5d2e2")
    ax.title.set_color("#edf5ff")
    for sp in ax.spines.values(): sp.set_color("#40536b")
    ax.grid(True, color="#34465d", alpha=.55)
    ax.legend(facecolor="#17263a", edgecolor="#40536b", labelcolor="#dce8f5")

def launch(case, upload=None):
    wd=tempfile.mkdtemp(prefix="glv_run_")
    if upload is not None:
        cp=os.path.join(wd,"coords.dat")
        with open(cp,"wb") as f: f.write(upload)
        case["airfoil"]["coords_file"]=cp
    jp=os.path.join(wd,"case.json")
    with open(jp,"w",encoding="utf-8") as f: json.dump(case,f,indent=2)
    out=os.path.join(wd,"out"); logpath=os.path.join(wd,"run.log")
    log=open(logpath,"w",encoding="utf-8")
    proc=subprocess.Popen([sys.executable,L.TOOL,"run",jp,"--out",out],cwd=wd,stdout=log,stderr=subprocess.STDOUT)
    return {"proc":proc,"out":out,"log":logpath,"handle":log,"closed":False,"start":time.time(),"case":case}

def show_run(key):
    run=st.session_state.get(key)
    if not run: return
    rc=run["proc"].poll()
    if rc is None:
        st.info(f"Solver running · {int(time.time()-run['start'])} seconds elapsed. Keep this page open.")
        time.sleep(2); st.rerun()
    if not run["closed"]:
        run["handle"].flush(); run["handle"].close(); run["closed"]=True
    if rc:
        st.error(f"Solver failed (exit code {rc}). Last log lines:")
        with open(run["log"],encoding="utf-8",errors="replace") as f:
            st.code("\n".join(f.read().splitlines()[-35:]),language="text")
        return
    result,report=L.read_result(run["out"])
    st.success("Solver completed. Check the report and warnings before interpreting results.")
    if "stations" in result:
        rows=[{"s/c":q.get("s"),"Ue/Uref":q.get("Ue"),"Re_theta":q.get("Re_theta"),"H":q.get("H"),"G_theta":q.get("G_theta")} for q in result.get("stations",[])]
        if rows: st.dataframe(rows,use_container_width=True,hide_index=True)
    else:
        a,b=st.columns(2)
        _ts=L.transition_summary(result,run["out"])
        a.metric("TS transition x/c",_ts["transition_x_over_c_TS"].split(" (")[0])
        b.metric("TS transition s/c",_ts["transition_s_over_c_TS"].split(" (")[0])
        if "(" in _ts["transition_x_over_c_TS"]: st.info("Transition "+_ts["transition_x_over_c_TS"])
        env=L.envelope(run["out"])
        if env is not None:
            fig,ax=plt.subplots(figsize=(10,3.8)); fig.patch.set_facecolor("#0b1220")
            ax.plot(env[0],env[1],lw=2.3,label="TS N-envelope")
            ax.axhline(float(run["case"]["airfoil"]["N_crit"]),ls="--",color="#e7a84b",label="Ncrit")
            ax.set(xlabel="Surface arc length s/c",ylabel="N-factor",title="Linear stability amplification")
            axes_style(ax); st.pyplot(fig,use_container_width=True); plt.close(fig)
    with st.expander("Full numerical report and validity warnings",expanded=True):
        st.code(report or "No report was produced.",language="text")
    st.download_button("Download report.txt",report or "","solver_report.txt","text/plain")
    st.download_button("Download result.json",json.dumps(result,indent=2),"solver_result.json","application/json")

def page_2d():
    st.subheader("Closed 2D amplitude–vorticity system")
    st.caption("Kolmogorov base flow · Linear eigenproblem · Nonlinear saturation")
    left,right=st.columns([1,2.2],gap="large")
    with left:
        k=st.slider("Wavenumber k",.2,.9,.5,.05)
        rmax=st.slider("Maximum Re / Rc",1.2,4.,3.,.1)
        go=st.button("▶ Compute closed system",type="primary",use_container_width=True)
    if go:
        with st.spinner("Solving linear eigenproblem..."):
            try:
                st.session_state["new2d"]=L.closed2d(float(k)); st.session_state["new2d_k"]=k
                st.session_state.pop("new2d_error",None)
            except Exception as e: st.session_state["new2d_error"]=str(e)
    if st.session_state.get("new2d_error"): st.error(st.session_state["new2d_error"])
    r=st.session_state.get("new2d")
    if r is None or st.session_state.get("new2d_k")!=k:
        right.info("Choose wavenumber and run the solver to display derived coefficients."); return
    with right:
        cols=st.columns(3)
        cols[0].metric("Critical Reynolds Rc",f'{r["Rc"]:.5f}')
        cols[1].metric("Closure κ(Rc)",f'{r["kappa"]:.5f}')
        cols[2].metric("Growth slope σ′",f'{r["sigma_p"]:.5f}')
        cols=st.columns(3)
        cols[0].metric("β₀",f'{r["beta0"]:.5f}'); cols[1].metric("η",f'{r["eta"]:.5f}')
        cols[2].metric("Peak amplitude²",f'{1/(4*r["kappa"]*r["Rc"]):.5f}')
        Re=np.linspace(r["Rc"]*1.001,r["Rc"]*rmax,300)
        amp,u0=L.saturation_curve(r["Rc"],r["kappa"],Re)
        approx=L.landau_quartic_a(r["Rc"],r["R2"],r["R4"],Re)
        fig,ax=plt.subplots(1,2,figsize=(12,4)); fig.patch.set_facecolor("#0b1220")
        ax[0].plot(Re,amp,lw=2.4,label="Closed system")
        ax[0].plot(Re,approx,"--",lw=2,label="Cubic-quintic truncation")
        ax[0].set(xlabel="Re",ylabel="Saturated amplitude a",title="Amplitude saturation"); axes_style(ax[0])
        ax[1].plot(Re,u0,lw=2.4,label="U0 = Rc / Re")
        ax[1].set(xlabel="Re",ylabel="Mean-flow amplitude U0",title="Mean-flow response"); axes_style(ax[1])
        st.pyplot(fig,use_container_width=True); plt.close(fig)
    st.caption("The repository documents about 2% agreement with full 2D equations at k=0.5 for Re=2.2 and 2.5 only; this does not validate other parameter combinations.")

def page_wing():
    st.subheader("Wing / boundary-layer transition")
    st.warning("eᴺ transition requires calibrated Ncrit. Swept-wing crossflow is not validated against published data. Respect laminar-separation warnings.")
    mode=st.radio("Geometry source",["NACA 4-digit","Coordinate file (Selig)","Stored example report"],horizontal=True)
    if mode=="Stored example report":
        names=L.list_examples()
        if not names: st.info("No stored examples found."); return
        name=st.selectbox("Example",names)
        if st.button("Load report"): st.session_state["new_example"]=L.example_report(name) or "No report found."
        if st.session_state.get("new_example"): st.code(st.session_state["new_example"],language="text")
        return
    with st.container(border=True):
        a,b,c=st.columns(3)
        with a:
            if mode=="NACA 4-digit": naca=st.text_input("NACA digits","0012"); upload=None
            else: naca=None; upload=st.file_uploader("Coordinates (.dat/.txt)",type=["dat","txt"])
            alpha=st.number_input("Angle of attack α (deg)",-10.,15.,0.,.5)
        with b:
            rec=st.number_input("Chord Reynolds number Re_c",1e5,3e7,3e6,1e5,format="%.3e")
            sweep=st.number_input("Sweep angle Λ (deg)",0.,60.,0.,5.)
        with c:
            ncrit=st.number_input("Ncrit",1.,15.,9.,.1)
            resolution=st.selectbox("Numerical resolution",["fast","nominal"])
    if st.button("▶ Run boundary-layer solver",type="primary",use_container_width=True):
        if naca is not None:
            if len(naca.strip())!=4 or not naca.strip().isdigit(): st.error("Enter exactly four NACA digits.")
            else:
                case=L.build_case("naca",naca=naca.strip(),alpha=alpha,Re_c=rec,sweep=sweep,N_crit=ncrit,resolution=resolution)
                st.session_state["new_wing_run"]=launch(case)
        elif upload is None: st.error("Upload a coordinate file first.")
        else:
            case=L.build_case("coords",coords_file="coords.dat",alpha=alpha,Re_c=rec,sweep=sweep,N_crit=ncrit,resolution=resolution)
            st.session_state["new_wing_run"]=launch(case,upload.getvalue())
    show_run("new_wing_run")

def page_blade():
    st.subheader("Concave-wall / turbine-blade stability")
    st.warning("Ue(s) and R(s) are prescribed inputs. The current driver does not infer blade pressure distribution or geometry from CAD.")
    presets={"Mild concave wall":"mild_concave_wall.json","Blade pressure side":"blade_pressure_side.json","Rotating blade":"blade_rotating.json","Custom":"__custom__"}
    selected=st.selectbox("Starting configuration",list(presets)); defaults={}
    if presets[selected]!="__custom__":
        p=os.path.join(L.EXAMPLES,presets[selected])
        if os.path.isfile(p):
            with open(p,encoding="utf-8") as f: defaults=json.load(f).get("concave_wall",{})
    a,b=st.columns(2)
    with a:
        rec=st.number_input("Chord Reynolds number Re_c",1e4,3e7,float(defaults.get("Re_c",5e5)),1e4,format="%.3e")
        ue=st.text_input("External velocity Ue(s)/Uref",str(defaults.get("Ue","1+0.9*np.tanh(s/0.3)")))
        radius=st.text_input("Concave radius R(s)/c",str(defaults.get("R_over_c",3.0)))
        rotation=st.number_input("Rotation Ωc/Uref",value=float(defaults.get("rotation_Omega_c_over_Uref",0.0)),step=.05)
    with b:
        s0=st.number_input("Start station s/c",.001,.5,float(defaults.get("s_start",.004)),.001)
        s1=st.number_input("End station s/c",.05,1.5,float(defaults.get("s_end",.7)),.01)
        stride=st.number_input("Station stride",1,200,int(defaults.get("station_stride",40)),1)
        wave_text=st.text_input("Spanwise wavelengths λz/c",",".join(map(str,defaults.get("wavelengths_over_c",[.004,.008,.016,.032]))))
        sat=st.checkbox("Local weakly nonlinear saturation estimate",value=defaults.get("saturation_at_s_over_c") is not None)
        sat_s=st.number_input("Saturation station s/c",.01,1.5,float(defaults.get("saturation_at_s_over_c",.5)),.01)
        march=st.checkbox("Non-similar vortex march",value=bool(defaults.get("non_similar_march",False)))
    if st.button("▶ Run blade stability solver",type="primary",use_container_width=True):
        try:
            waves=[float(q.strip()) for q in wave_text.split(",") if q.strip()]
            if not waves or min(waves)<=0 or s1<=s0: raise ValueError("Use positive wavelengths and an end station greater than the start.")
            try: radius_value=float(radius)
            except ValueError: radius_value=radius
            wall={"Re_c":float(rec),"Ue":ue,"R_over_c":radius_value,"rotation_Omega_c_over_Uref":float(rotation),"s_start":float(s0),"s_end":float(s1),"wavelengths_over_c":waves,"station_stride":int(stride),"non_similar_march":bool(march)}
            if sat: wall["saturation_at_s_over_c"]=float(sat_s)
            case={"name":f"Concave wall Re_c={rec:g}","type":"concave_wall","concave_wall":wall}
            st.session_state["new_blade_run"]=launch(case)
        except Exception as e: st.error(str(e))
    show_run("new_blade_run")

def page_validation():
    st.subheader("Verification, validation and limitations")
    st.markdown("""
**Documented verification**
- 2D closed-system coefficients recomputed from the linear eigenproblem for k = 0.3–0.8.
- Saturated amplitude within about 2% of the full 2D equations at k = 0.5 for Re = 2.2 and 2.5 (one resolution).
- NACA 0012 at α = 0: x/c(N = 8.14) = 0.3511 against 0.349 (Halila et al., LST).
- Boundary-layer and stability checks are described in the solver technical documentation.

**Not established by the repository**
- Swept-wing crossflow transition against published data: only 1 of 5 ASU NLF(2)-0415 transition locations is reported within 10%.
- No published attached-flow benchmark for absolute transition location on a real airfoil.
- Görtler growth on real blades is an indicator, not a validated transition prediction.
- Nonlinear Görtler saturation is limited to frozen Falkner–Skan profiles and its stated validity range.
- Compressibility, free-stream turbulence and separation bubbles are outside documented validation.
""")
    doc=os.path.join(os.path.dirname(L.TOOL),"README_TOOL.md")
    if os.path.isfile(doc):
        with open(doc,"rb") as f: st.download_button("Download solver technical documentation",f.read(),"README_TOOL.md","text/markdown")

with st.sidebar:
    st.markdown("### WORKSPACE")
    st.caption("COUPLED FLOW PHYSICS")
    page=st.radio("NAVIGATION",["Overview","2D GL–Vorticity","Wing / Boundary Layer","Turbine Blade","Turbine Stage","Verification"],label_visibility="collapsed")
    st.divider()
    st.markdown("**Numerical core**")
    st.caption("app_logic.py · paper_code · wingblade.py")
    st.caption("Independent UI; original app.py is unchanged.")

if page=="Overview":
    st.header("Simulation workspace")
    st.caption("Select a physics module from the navigation panel.")
    a,b,c=st.columns(3); a.metric("Physics modules","03"); b.metric("Numerical engines","02"); c.metric("Legacy interface","Preserved")
    x,y=st.columns(2)
    with x:
        with st.container(border=True):
            st.markdown("#### 01 · 2D GL–Vorticity")
            st.write("Closed amplitude–mean-flow system, eigenproblem-derived coefficients and saturation curves.")
        with st.container(border=True):
            st.markdown("#### 02 · Wing / Boundary Layer")
            st.write("NACA or coordinate input, boundary-layer solution and TS eᴺ envelope.")
    with y:
        with st.container(border=True):
            st.markdown("#### 03 · Turbine Blade")
            st.write("Concave-wall and rotating-flow stability analysis using the existing solver.")
        with st.container(border=True):
            st.markdown("#### 04 · Verification")
            st.write("Documented verification evidence, limitations and interpretation warnings.")
    st.info("Scientific integrity: documented validity limits are preserved; unvalidated indicators are not labelled as validated predictions.")
elif page=="2D GL–Vorticity": page_2d()
elif page=="Wing / Boundary Layer": page_wing()
elif page=="Turbine Blade": page_blade()
elif page=="Turbine Stage":
    st.subheader("Turbine stage – meanline performance"); L.turbine_ui(st, plt, L)
else: page_validation()

st.markdown('<div class="topline"></div>',unsafe_allow_html=True)
st.caption("GL–Vorticity Simulation Suite · Independent professional interface · Existing numerical routines preserved")
