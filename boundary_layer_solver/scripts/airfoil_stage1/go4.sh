#!/bin/bash
# usage: go4.sh tag Re_arg   (liner Cp, real arc, 8 wavenumbers lambda/c_n 0.004-0.014, XCUT 0.75)
export PYTHONPATH=/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5:/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5/scripts/airfoil_stage1 COORDS=/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5/tool/examples/nlf2_0415_selig.dat STAGX=0.0039
mkdir -p /tmp/claude-0/runs/$1; cd /tmp/claude-0/runs/$1
BM=$(python3 -c "import math;s=math.sqrt($2);print(2*math.pi/(0.014*s),2*math.pi/(0.004*s))")
set -- $1 $2 $BM
XCUT=0.75 BMIN=$3 BMAX=$4 python3 /tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5/scripts/airfoil_stage1/run_swept.py cp:/tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5/tool/examples/nlf_panel_liner_a-4.csv:real -4 $2 45 $1 70 8 44 > $1.log 2>&1
