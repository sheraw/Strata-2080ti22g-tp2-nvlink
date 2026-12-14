#!/usr/bin/env python3
"""One reverse-order pair, same recorded full trajectory; restore original service."""
import pathlib,subprocess,json,os,urllib.request
R=pathlib.Path(__file__).resolve().parents[1];P=R/'diagnostics/compute/replay-corrected/window-full';S='/home/linger/桌面/strata-tp2-rvn.sh';C=R/'strata-ista-iq3_s-tp2.json';orig=json.loads(C.read_text())
s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
subprocess.run([S,'stop'],check=True)
try:
 for n in ['candidate','reference']:
  case=json.loads((P/(n+'-command.json')).read_text());env=dict(os.environ);env.update(case['env'])
  with (P/(n+'-reverse.log')).open('w') as f:r=subprocess.run(case['args'],cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
  print(n,'exit',r.returncode,flush=True)
  if r.returncode:break
finally:
 clean=dict(os.environ)
 for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:clean.pop(k,None)
 subprocess.run([S,'start'],env=clean,check=True);print('RESTORED',json.loads(C.read_text())==orig,flush=True)
