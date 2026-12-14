#!/usr/bin/env python3
"""Use a separate diagnostic config/binary; restore production in finally."""
import pathlib,json,subprocess,urllib.request,os
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--layer',type=int,default=18);a=ap.parse_args()
R=pathlib.Path(__file__).resolve().parents[1];O=R/f'diagnostics/compute/replay-corrected/real-layer{a.layer}';O.mkdir(exist_ok=True)
C=R/'strata-ista-iq3_s-tp2.json';S='/home/linger/桌面/strata-tp2-rvn.sh';orig=json.loads(C.read_text());cfg=dict(orig);cfg['exe']=str(R/'build-cuda13-tests/strata');cfg['env']=orig.get('env',{})|{'STRATA_EXPERT_SNAPSHOT':str(O/f'layer{a.layer}.bin'),'STRATA_EXPERT_SNAPSHOT_LAYER':str(a.layer),'STRATA_EXPERT_SNAPSHOT_MIN_POS':'80000','STRATA_DECODE_TIMING':'1'}
D=O/'diagnostic-config.json';D.write_text(json.dumps(cfg,indent=2));base=dict(os.environ)
for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:base.pop(k,None)
s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
subprocess.run([S,'stop'],check=True)
try:
 with (O/'server.log').open('w') as f:
  child=subprocess.Popen(['python3','terminal/serve/server.py','--engine','strata','--config',str(D),'--host','127.0.0.1','--port','8095','--parallel','1'],cwd=R,stdout=f,stderr=subprocess.STDOUT)
  import time
  ready=False
  for _ in range(300):
   if child.poll() is not None:raise RuntimeError('diagnostic server exited')
   try:
    s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status',timeout=2))
    if s.get('loaded'):ready=True;break
   except OSError:pass
   time.sleep(1)
  if not ready:raise RuntimeError('server readiness timeout')
  subprocess.run(['python3','tools/supply_diag_run.py','--context','85000','--out',str(O/'code85k')],cwd=R,check=True)
  print('SNAPSHOT_EXISTS',(O/f'layer{a.layer}.bin').exists(),flush=True)
finally:
 if 'child' in locals() and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 subprocess.run([S,'start'],env=base,check=True)
 print('RESTORED',json.loads(C.read_text())==orig,flush=True)
