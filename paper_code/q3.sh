a=$1
M38="[(n,m) for n in range(3) for m in range(39) if (n+m)%2==0 and (n,m)!=(0,0)]"
M28="[(n,m) for n in range(3) for m in range(29) if (n+m)%2==0 and (n,m)!=(0,0)]"
TH_DEG=30 NZ=116 python3 trunc3.py 7756.7 $a 600 R30_${a}_38 "$M38" 8 | tail -1
TH_DEG=30 NZ=86 python3 trunc3.py 7756.7 $a 600 R30_${a}_28 "$M28" 8 | tail -1
TH_DEG=30 NZ=38 python3 red3k.py 7756.7 $a 600 M3 8 r30_$a
