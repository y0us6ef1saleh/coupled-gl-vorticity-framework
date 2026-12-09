M28="[(n,m) for n in range(3) for m in range(29) if (n+m)%2==0 and (n,m)!=(0,0)]"
M20="[(n,m) for n in range(3) for m in range(21) if (n+m)%2==0 and (n,m)!=(0,0)]"
for a in 3e-4 4e-4; do
 TH_DEG=60 NZ=86 python3 trunc3.py 13435 $a 600 R60_${a}_28 "$M28" 8 | tail -1
 TH_DEG=60 NZ=62 python3 trunc3.py 13435 $a 600 R60_${a}_20 "$M20" 8 | tail -1
 TH_DEG=60 NZ=26 python3 red3k.py 13435 $a 600 M2 8 r60_$a
done
