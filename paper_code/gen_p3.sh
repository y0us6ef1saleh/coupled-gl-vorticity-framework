#!/bin/bash
# usage: one line per job: TH Re a0 T mmax tag
TH=$1;RE=$2;A=$3;T=$4;MM=$5;TAG=$6
NZ=$((3*MM+1))
TH_DEG=$TH NZ=$NZ python3 tr3dgen.py $RE $A $T 0.05 2 $MM 8 $TAG > log_$TAG.txt 2>&1
