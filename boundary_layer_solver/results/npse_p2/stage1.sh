#!/bin/bash
cd /tmp/claude-0/-home-claude/d227d916-238d-5419-bcd1-51f91f0a28da/scratchpad/blsolver_pkg5
for A0 in 0.001 0.002 0.004; do
 for pair in "0.003 0.005" "0.004 0.006" "0.008 0.004"; do
  set -- $pair
  for L in $1 $2; do
    [ "$A0" != "0.001" ] && [ "$L" == "0.004" ] && [ "$pair" == "0.008 0.004" ] && continue
    LAMCS=$L python3 scripts/crossflow/run_table2_npse.py 3.27e6 $A0 > /tmp/claude-0/runs/p2/r_${A0}_${L}.log 2>&1 &
  done
  wait
 done
done
echo done > /tmp/claude-0/runs/p2/stage1.done
