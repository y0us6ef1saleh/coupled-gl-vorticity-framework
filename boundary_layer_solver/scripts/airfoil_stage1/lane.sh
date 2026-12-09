#!/bin/bash
# usage: lane.sh conv(A|B) : runs the six Re_c sequentially
for R in 1.92e6 2.19e6 2.37e6 2.73e6 3.27e6 3.73e6; do
  if [ "$1" = "A" ]; then RA=$(python3 -c "print(float(\"$R\")*0.5)"); else RA=$R; fi
  /tmp/claude-0/runs/go4.sh T$1_$R $RA
done
