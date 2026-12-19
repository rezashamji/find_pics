"""Copy local files into the cluster's find_pics/.cache/worktrees/look74/ through the gatekeeper (hex over `run`; the
cluster has no remote for this unpushed branch). Usage: python3 -I scripts/look74/put.py file [file ...]"""
import os, subprocess, sys
GK = "/Users/rezashamji/find_pics/data/private/sandbox/fp_cluster.py"
for p in sys.argv[1:]:
    hx = open(p, "rb").read().hex()
    dst = ".cache/worktrees/look74/" + os.path.basename(p)
    cmd = f"mkdir -p .cache/worktrees/look74 && python3 -c 'import sys; open(sys.argv[1], \"wb\").write(bytes.fromhex(sys.argv[2]))' {dst} {hx}; wc -c {dst}"
    r = subprocess.run(["python3", "-I", GK, "run", cmd], capture_output=True, text=True)
    print(p, r.stdout.strip(), r.stderr.strip()[-200:])
