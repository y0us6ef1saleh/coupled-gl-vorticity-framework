# blsolver: oblique-wave transition in parallel boundary layers (Blasius, Falkner-Skan, user profiles) and channels

Truncated velocity-vorticity (v, eta) Galerkin model with Chebyshev collocation in the wall-normal direction.
Python 3.9+, NumPy and SciPy only.  No installation: run from this folder.

## ملخص بالعربية
حلّال زمني (temporal) لانتقال الموجات المائلة في تدفق مواز: طبقة Blasius، عائلة Falkner–Skan (تدرّج ضغط)، أي بروفايل تعطيه كجدول (جناح، ريشة توربين، قياس)، وقناة Poiseuille. يحتوي على: محلّل خطي (Orr–Sommerfeld/Squire)، حلّال لاخطي Galerkin، تشخيصات (طاقة، فحص مستقل للحد اللاخطي، ميزانية معدل النمو). المحدوديات الأساسية في قسم "Limits" أدناه، وأهمها: الصيغة زمنية ومتوازية (لا مكانية ولا غير متوازية)، ولا تشمل انحناءً ولا دوراناً ولا انضغاطية، ولا تُقبل النتائج إلا داخل نافذة اتفاق تقطيعين مكانيين.

## Quick start
```
python tests/validate.py --quick            # ~1.5 min
python tests/validate.py                    # ~2.5 min, adds channel regression
python -m blsolver critical --profile blasius                 # Re_c = 519.07
python -m blsolver linear --profile blasius --Re 1000 --alpha 0.2676
python -m blsolver run --profile blasius --Re2d 1000 --k 0.2676 --theta 45 --a0 3e-4 --T 600 --mmax 14 --ystar 2.0 --out run.pkl
python examples/ex2_blasius_nonlinear.py
```
Python:
```python
from blsolver import profiles as P, Solver, default_modes, diagnostics as Dg, linear as Lin, Grid
prof = P.blasius(ymax=30)                       # or P.falkner_skan(betaH), P.from_table(y, U), P.channel()
sol  = Solver.from_squire(prof, Re2d=1000., k=0.2676, theta_deg=45., modes=default_modes(2, 14), N=120, dt=0.05)
rec  = sol.run(T=600, a0=3e-4, ystar=2.0, record_every=20)     # list of (t, dU, V, E)
S    = Dg.summary(sol, rec)                     # t, |v11(y*)|, |v02(y*)|, max|dU|, E11, E_streaks
b    = Dg.growth_budget(sol, *rec[20][1:])      # lam0, dU, dS, dfull (linear chain on four bases)
```

## Spatial linear theory (new)
`blsolver.spatial`: exact spatial eigenvalue alpha (complex, real omega and beta; quartic polynomial eigenproblem, companion form), Gaster transformation, group velocity, and the e^N integral for Blasius at fixed frequency.
CLI: `python -m blsolver spatial --Re 1000 --omega 0.09488`, `python -m blsolver nfactor --F 1e-4 --Rstart 740 --Rend 1220`.  Example: examples/ex5_spatial_nfactor.py.
This is *local parallel* spatial theory (the basis of e^N methods).  There is **no nonlinear spatial solver** in this package (no nonlinear PSE or spatial DNS): nonlinear results remain temporal.  Temporal nonlinear growth cannot be converted to spatial growth beyond the linear Gaster relation.

## What the model is
* Flow U_b(y) + dU(y,t) + perturbations, Fourier modes exp(i n alpha x + i m beta z), n<=nmax (default 2), m<=mmax, parity (n+m) even
  by default, with the z -> -z symmetry (oblique pair).  Wave pair: (alpha, beta) = k (cos theta, sin theta), Re = Re2d / cos theta
  (Squire).  Re is based on the profile length unit (delta* for the boundary layers; half height for the channel).
* v-eta equations, Crank-Nicolson (viscous) + Adams-Bashforth 2 (everything else), dealiased in x and z (Nx >= 3 nmax+1, Nz >= 3 mmax+1).
* Mean flow: dU_t = dU''/Re + Reynolds-stress forcing; dU = 0 at the wall and at the top (boundary layers), constant flux (channel).
* Amplitude a0 = |v11(y*)|: choose y* near the maximum of |v11| (default) or any height; interpolation is spectral so results do not depend on node positions.

## Limits (read before using results)
1. **Temporal and parallel.**  The base flow is frozen: its streamwise growth and viscous spreading are ignored.  Growth is in time at fixed real wavenumber, not in space.  Converting to spatial growth needs a group velocity and does not capture non-parallel effects.
2. **No curvature, rotation, compressibility, free-stream turbulence, roughness or receptivity.**  Wings and turbine blades have some or all of these; this solver covers only the incompressible 2D boundary-layer profile at one station (see "Applications").
3. **Truncation.**  nmax = 2 and the chosen mmax.  *Always run two spanwise truncations and use only the time window in which v11 and v02 at y* agree to ~2%.*  In the Blasius runs, windows ended at t=560 (a0=3e-4) and t=230 (a0=1e-3) while the mean-flow distortion was still only 0.03-0.04; beyond that the results depend on the truncation.
4. **Grid.**  Default N=120, Y=30 (linear map).  With a stretched map (stretch=a) the largest spacing below y=20 must stay <= ~0.9: tests with spacings >= 1.07 blew up (a warning is issued).  stretch=8-12 with y1=40 worked.
5. **Budget.**  `growth_budget` gives the linear growth rate on four bases (lam0, +mean flow, +streaks, both).  `nonlinear_remainder` separates the direct nonlinear term nu_nl (wave set to the eigenshape, harmonics slaved) from the lag (actual growth - g1); after the sign correction (RESULTS section 9) it still gives 3.8% in the channel (0.4-5% range) but in the boundary layers nu_nl is large near the peak; see RESULTS section 50 for the exact separation of the shape lag.  Closure C1 itself is not part of this package.
6. Mean-flow distortion above ~0.3-0.4 of U_e is outside what this truncated model can represent reliably; the run stops at 0.6.
7. Accuracy checked only against: Blasius critical Re, Squire identity, the original channel code, internal convergence.  No oblique-stage nonlinear Blasius result from the literature was available, so the nonlinear Blasius results are **not** validated against independent data.  Falkner-Skan critical Re other than betaH=0 were not compared with the literature.

## Applications
* **Wing / airfoil, turbine blade:** compute (or measure) the boundary-layer profile at a station, normalise y by the displacement thickness and U by the edge velocity, give it to `P.from_table(y, U, noise=...)`; Re = U_e delta*/nu.  Check `prof.info['rms_fit']` (should be about `noise`) and the shape factor H.  Tabulated profile accuracy (Blasius, 150 points, clean): growth rate within 2e-5 relative; with noise 1e-4 in U: 3e-3.
  Adverse gradients (suction side, decelerating regions) correspond to betaH < 0 and lower critical Reynolds numbers (table below); favourable gradients (accelerating) to betaH > 0.  The Falkner-Skan family is a quick surrogate for the local pressure gradient only; it is not a wing calculation.
* **Channel:** `P.channel()` reproduces the original channel code to 3e-7 (limited by stored digits).

Falkner-Skan critical Reynolds numbers (this package): betaH = -0.15: 126; -0.10: 198; -0.05: 316; 0: 519.1; +0.10: 1370; +0.30: 4533; +1.0: 12284.

## Falkner-Skan nonlinear and neutral curves
results/fs_neutral_curves.png; RESULTS.md sections 7-8 (three pressure gradients, budgets, truncation windows).

## PSE / NPSE
See results/RESULTS.md sections 10-11 (LPSE checks, NPSE validation against the temporal Galerkin model, non-parallel runs, limits).  Version 4 corrects an error in nonlinear_remainder (RESULTS section 9).

## Validation (tests/validate.py) -- all pass
Blasius H and f''(0); critical Re 519.07 (literature ~519.4), same at N=100/Y=30 and N=160/Y=40; Squire identity 1e-12; table profile 1.6e-5; time stepper vs eigenvalue 7e-5; nonlinear term rotational vs convective 5.8e-5 at N=160 (energy transfer 1e-15); convergence in N/domain/map 2e-7; channel regression <= 3e-7.
Details and the Blasius/Falkner-Skan nonlinear runs: results/RESULTS.md.

## Files
blsolver/pse.py (LPSE, Blasius) | npse.py (NPSE) | tests/validate_pse.py, validate_npse.py, validate_harmonic_sign.py | blsolver/grid.py (Chebyshev grid, optional stretched map, interpolation) | profiles.py | linear.py (modal analysis, critical Re, neutral curves) | spatial.py | galerkin.py (Solver) | diagnostics.py (energies, independent nonlinear check, budget) | cli.py | tests/validate.py | examples/ | results/
