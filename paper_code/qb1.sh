TH_DEG=30 NZ=38 python3 trunc4.py 7756.7 2e-4 1000 B30a "[(n,m) for n in range(3) for m in range(13) if (n+m)%2==0 and (n,m)!=(0,0)]" 8 | tail -n1
TH_DEG=30 NZ=38 python3 trunc4.py 7756.7 4e-4 1200 B30b "[(n,m) for n in range(3) for m in range(13) if (n+m)%2==0 and (n,m)!=(0,0)]" 8 | tail -n1
TH_DEG=45 NZ=26 python3 trunc4.py 9500 4e-4 600 B45b "[(n,m) for n in range(3) for m in range(9) if (n+m)%2==0 and (n,m)!=(0,0)]" 8 | tail -n1
