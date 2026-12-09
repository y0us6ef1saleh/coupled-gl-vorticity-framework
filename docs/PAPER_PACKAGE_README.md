# Oblique-transition reduced model: run files and paper

code/   all Python and shell scripts (run from inside code/)
paper/  LaTeX project: main.tex, macros.tex, sections/, figures; build with pdflatex main.tex (twice)

Dependencies: Python 3, numpy, scipy, matplotlib.
Mandatory env vars: TH_DEG=30|45|60 ; NZ=26 (45/60 deg, m<=8), 38 (30 deg, m<=12), 50/62/86/116 for larger references.
Optional: CFG=30 (30-deg mode set in c1.py), GEO=1 (lag term), REB, PART (periodic save).
Re: 7756.7 (30 deg), 9500 (45 deg), 13435 (60 deg); Re*cos(theta)=6717.5, K=1.02056.

Run order
1. References (eigenvector IC, periodic save): trunc4.py (see q1.sh, qb1.sh for full batches); check the 2% agreement window.
2. Closures:   NZ=26 TH_DEG=45 python3 red3k.py Re a0 T variant reb tag      (M2, M3, M4, M5, N0, N2, M)
3. C1:         NZ=26 TH_DEG=45 python3 c1.py Re a0 T DT KE tag
4. Budget/kernel: c1lam.py, c1bud.py, bparse.py, c1resp.py, c1lin.py
5. Analysis: scan_an*.py ; figures: mkfig.py (C1, budget), mkfig2.py (windows, validity, variants, trajectories, kernel)
6. Resolution tests: sens.py (dt), sens2.py (N, L2-normalised IC):  NZ=26 TH_DEG=45 python3 sens2.py N T tag
7. Linear benchmark: python3 pp.py   (growth rate at Re=5700, 5772.22, 5800)
8. Nonlinear benchmark (2D Landau coefficient at Re_c=5772.22):
   NZ=4 TH_DEG=0 python3 landau2d.py A dt T tag     # time stepper, amplitude locked; FIXP=1 for constant pressure gradient
   python3 wnl2d.py A1 A2 ...                        # independent steady Newton solver; FIXP=1 for constant pressure gradient
   mu2 = lim g/A^2 ; Richardson in dt for landau2d.py (error is O(dt^2)); psi-normalisation = K^2 * v-normalisation.

Data (.pkl, ~0.7 GB) are not included; regenerate with the scripts. mkfig2.py needs the regenerated data.
Exploratory scripts (gen*, phys*, wnl*, ...) were not re-verified (wnl2d.py is verified, see paper Table 1).
