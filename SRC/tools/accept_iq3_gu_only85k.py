#!/usr/bin/env python3
"""Same-build 85K code acceptance, GU-only switch; no snapshot overhead, always restore production."""
import pathlib,json,subprocess,urllib.request,os,time
R=pathlib.Path(__file__).resolve().parents[1];O=R/'diagnostics/compute/replay-corrected/iq3-gu-only-code85k';O.mkdir(exist_ok=True)
C=R/'strata-ista-iq3_s-tp2.json';S='/home/linger/桌面/strata-tp2-rvn.sh';orig=json.loads(C.read_text());base=dict(os.environ)
for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:base.pop(k,None)
s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
subprocess.run([S,'stop'],check=True);child=None
try:
 for arm in [0,1]:
  d=O/f'arm{arm}';d.mkdir(exist_ok=True);cfg=dict(orig);cfg['exe']=str(R/'build-cuda13-tests/strata');cfg['log']=str(d/'engine.log');cfg['env']=orig.get('env',{})|{'STRATA_SM75_IQ3_FUSED_GU':str(arm),'STRATA_DECODE_TIMING':'1'}
  c=d/'config.json';c.write_text(json.dumps(cfg,indent=2))
  with (d/'server.log').open('w') as f:
   child=subprocess.Popen(['python3','terminal/serve/server.py','--engine','strata','--config',str(c),'--host','127.0.0.1','--port','8095','--parallel','1'],cwd=R,stdout=f,stderr=subprocess.STDOUT)
   ready=False
   for _ in range(300):
    if child.poll() is not None:raise RuntimeError('server exited')
    try:
     if json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status',timeout=2)).get('loaded'):ready=True;break
    except OSError:pass
    time.sleep(1)
   if not ready:raise RuntimeError('readiness timeout')
   subprocess.run(['python3','tools/supply_diag_run.py','--context','85000','--out',str(d/'result'),'--log',cfg['log']],cwd=R,check=True)
   child.terminate();child.wait(timeout=30);child=None
finally:
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 subprocess.run([S,'start'],env=base,check=True)
 print('RESTORED',json.loads(C.read_text())==orig,flush=True)
