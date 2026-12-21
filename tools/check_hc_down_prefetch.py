#!/usr/bin/env python3
import subprocess,pathlib,os
R=pathlib.Path(__file__).resolve().parents[1];p=R/'diagnostics/compute/replay-corrected'
for v in [0,1]:
 e=dict(os.environ,STRATA_HC_DOWN_PREFETCH=str(v),STRATA_GR_UP75_PREFETCH='0',STRATA_GR_FAST='0',STRATA_GR_V3='0',STRATA_GR_V70='0',STRATA_GR_UP_WIDE='0',STRATA_GR_UP75='1',STRATA_HC_SPLIT='2')
 r=subprocess.run([str(R/'build-cuda13-tests/fused_gr_bench'),'100','1','8','5'],env=e,capture_output=True,text=True)
 (p/f'hc-down-prefetch-{v}.log').write_text(r.stdout+r.stderr);print('prefetch',v,'exit',r.returncode,flush=True)
 for l in (r.stdout+r.stderr).splitlines():
  if 'prefetch' in l.lower() or 'differing' in l or 'BF16 verified' in l or ('COLD' in l and 'fast 0' in l and any(f'T {t} ' in l for t in [3,4,6,8])):print(l,flush=True)
 if r.returncode:raise SystemExit(r.returncode)
