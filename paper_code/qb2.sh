TH_DEG=60 NZ=26 python3 trunc4.py 13435 2e-4 1000 B60a "[(n,m) for n in range(3) for m in range(9) if (n+m)%2==0 and (n,m)!=(0,0)]" 8 | tail -n1
TH_DEG=60 NZ=26 python3 trunc4.py 13435 4e-4 300 B60b "[(n,m) for n in range(3) for m in range(9) if (n+m)%2==0 and (n,m)!=(0,0)]" 8 | tail -n1
