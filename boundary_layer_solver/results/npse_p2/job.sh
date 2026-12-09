#!/bin/bash
cd /tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5
A0=$1; L=$2
LAMCS=$L python3 scripts/crossflow/run_table2_npse.py 3.27e6 $A0 > /tmp/claude-0/runs/p2/r_${A0}_${L}.log 2>&1
