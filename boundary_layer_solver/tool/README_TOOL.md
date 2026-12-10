# wingblade.py - running the package on a wing or a turbine blade (engineer-facing)

Requirements: Python 3 with numpy, scipy (no other packages).  From the package root:

    python tool/wingblade.py selftest                      # validation tests (a few minutes)
    python tool/wingblade.py run tool/examples/wing_naca0012.json        --out out_wing
    python tool/wingblade.py run tool/examples/swept_wing_naca0012.json  --out out_swept   (15-30 min)
    python tool/wingblade.py run tool/examples/blade_pressure_side.json  --out out_blade   (~2 min)
    python tool/wingblade.py run tool/examples/blade_rotating.json       --out out_rot

Each run writes `report.txt` (human-readable, ends with the WARNINGS block) and `result.json`.

## Inputs (JSON)
**airfoil** (`"type":"airfoil"`): `naca` (4 digits), `alpha_deg`, `Re_c` (chord Reynolds number), `sweep_deg` (0 = 2-D), `N_crit`,
`resolution` ("fast" | "nominal" | "fine"), and for sweep > 0 `run_crossflow:true`, `n_beta`, `n_stations`.
Output: TS e^N crossings (N = 5, 7, 9, 11) as s/c on the upper surface, transition location at `N_crit`, laminar separation location (the validity
limit: nothing downstream of it may be used), crossflow N crossings (stationary waves).

**concave_wall** (`"type":"concave_wall"`): `Re_c` (based on chord and reference velocity), `Ue` (expression in `s`, or table [[s/c, Ue/Uref],...]),
`R_over_c` (number, expression or table; wall radius of curvature, concave), `rotation_Omega_c_over_Uref` (frame rotation about the spanwise axis),
`s_start`, `s_end`, `wavelengths_over_c` (spanwise wavelengths to evaluate), `station_stride`.
Output per station: Re_theta, shape factor, G_theta = Re_theta sqrt(theta/R), G/G_c (>1 locally supercritical), local spatial growth gamma (per delta*),
and integrated local N_G per spanwise wavelength; the run stops at laminar separation (shape factor > 3.5).

## What is validated (see results/RESULTS.md) and what is not
Validated: BL solver vs similarity; LST vs flat plate (1e-4); 3-D LST vs published Falkner-Skan-Cooke table (1.5e-4); Goertler/Coriolis eigenproblem vs
Taylor-Couette (3389.9 vs 3390), Rayleigh-Benard analogue (1707.7618 vs 1707.762), Smith 1955 neutral values (within ~10% for A>=3).
NOT validated: absolute transition location on a real airfoil (no published attached-flow benchmark compared), swept-wing crossflow N (no published
benchmark), Goertler growth in real blades (parallel indicator only; growth is non-unique, receptivity dominates), nonlinear saturation in the driver
(coefficients exist only for frozen Falkner-Skan profiles in scripts/curvature), compressibility, free-stream turbulence, separation bubbles.
The tool never claims a transition prediction from Goertler vortices.

## Saturation option (v24)
Add `"saturation_at_s_over_c": 0.5` to a `concave_wall` case: at the nearest station, for each supercritical wavelength the tool runs short nonlinear marches on a locally equivalent frozen Falkner-Skan profile (matched H, lambda*delta*, G^2/Gc^2) and reports Landau beta0, beta2 and A_sat. Computed only for G^2/Gc^2 <= 10 (the verified range), accelerating/zero pressure gradient only, no rotation; A_sat is flagged valid only for A <= 0.15. Parametric indicator, not validated against published nonlinear Goertler results.
Example: examples/mild_concave_wall.json (R=3c). The example gives A_sat = 0.46 for lz/c=0.004 (flagged OUTSIDE Landau validity) - i.e. the Landau estimate is unusable there; the honest result is 'saturation amplitude not predicted by the weakly nonlinear form'.

## Airfoil from a coordinate file (v32)
Instead of "naca":"0012" give `"coords_file":"path.dat"` (path relative to the working directory or absolute) in the `airfoil` block. Formats: Selig (name line, then x y from the upper trailing edge round the leading edge to the lower trailing edge, either orientation accepted), Lednicer (name line, "nu nl" counts, upper block LE->TE, lower block LE->TE), or plain x y pairs. The shape is chord-normalised and a small trailing-edge gap is closed. Check: NACA 0012 coordinates written to Selig and Lednicer files reproduce the formula geometry (circulation 0.059286 vs 0.059286; panel velocity difference <8e-4 from 6-digit rounding). Quality warning: the panel method needs smooth coordinates (>= 150 points, no kinks); noisy coordinates give a noisy Ue and a noisy N curve. Not validated against any measured transition for a non-NACA section yet.

## Swept-wing crossflow: accuracy warning (ASU benchmark, RESULTS 38-41)
Against the ASU NLF(2)-0415 experiment (45 deg sweep, alpha = -4 deg, UWT liner) the stationary-crossflow N is of the right order (11 with Re_n = Re_c cos^2(sweep), 18.8 with Re_n = Re_c; published 15) but the transition location at six Re_c is NOT reproduced (up to +50% with cos^2, -50% with Re_c). Treat the swept-wing crossflow N as an order-of-magnitude indicator, not as a transition predictor; it is very sensitive to the input pressure distribution (take Cp from a verified source and check the surface labels: upper and lower curves can cross).

## Case type `turbine_stage` (meanline, added in RESULTS §51)
`python tool/wingblade.py run tool/examples/turbine_stage.json` - one axial stage, perfect gas, velocity triangles. Inputs: T01, p01, p3 (static exit), mdot, gamma, cp, alpha1_deg (from the TANGENTIAL direction), R (reaction relative to the total-to-static isentropic drop), phi, psi, beta2_deg (default: beta1 if R=0, alpha1 if R>0), and either u or rpm+d_mean.
Outputs: ACTUAL operating point (u/c1, efficiencies eta_ts and eta_tt, specific work, power, nozzle/rotor/stage pressure drops, angles) and the OPTIMUM blade-speed ratio for eta_ts (equal to max work at fixed pressure ratio) and for eta_tt, plus a u/c1 sweep.
Not coupled to the boundary-layer solver; phi, psi are inputs; no steam tables, no leakage/disc/tip losses. Tests: tests/validate_turbine.py.
Steam: set `"fluid":"steam"` (see tool/examples/turbine_stage_steam.json). Inlet state from (p01, T01) superheated; isentropic drops, nozzle-exit pressure and exit state (temperature, dryness) come from IAPWS-IF97 via the `iapws` package (`pip install iapws`, listed in requirements.txt). Moisture losses are not modelled.

## Case type `turbine_blade` (stage -> cascade -> boundary layers, RESULTS §54)
`python tool/wingblade.py run tool/examples/turbine_blade_rotor.json` : the stage operating point (same `turbine_stage` block) plus a `blade` block (row rotor|nozzle, chord, mu, pitch_to_chord, thickness, Tu, optional coords_file + stagger_deg). Steps: cascade potential flow (tool/cascade.py, periodic panel method, Kutta) on a generated circular-arc blade (or your coordinates) with the stage's inlet/outlet flow angles -> Ue(s) and curvature on both surfaces -> pressure side: Görtler indicator (concave_wall with Ue/R tables); suction side: TS e^N (airfoil pipeline, `ue_file` table mode) with N_crit = -8.43-2.4 ln(Tu) (Mack). Read the WARNINGS block: incompressible, laminar, no bypass transition, rotation not applied, not validated on turbine data.
