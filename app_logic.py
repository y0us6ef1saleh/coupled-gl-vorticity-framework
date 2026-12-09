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
