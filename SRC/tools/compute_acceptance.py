#!/usr/bin/env python3
"""One package acceptance: 1K normal code then identical task at 85K; no tuning."""
import subprocess,sys,pathlib
root=pathlib.Path(__file__).resolve().parents[1];out=sys.argv[1]
for name,ctx in [('1k',0),('85k',85000)]:
 cmd=[sys.executable,str(root/'tools/supply_diag_run.py'),'--out',str(root/out/name)]
 if ctx:cmd+=['--context',str(ctx)]
 subprocess.run(cmd,check=True,cwd=root)
