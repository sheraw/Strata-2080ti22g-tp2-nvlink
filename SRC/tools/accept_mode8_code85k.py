#!/usr/bin/env python3
"""One same-day production/default vs mode8 acceptance on the same real 85K code task."""
import pathlib,json,subprocess,os,urllib.request,shutil,re
R=pathlib.Path(__file__).resolve().parents[1];O=R/'diagnostics/compute/replay-corrected/code85k';O.mkdir(parents=True,exist_ok=True)
C=R/'strata-ista-iq3_s-tp2.json';S='/home/linger/桌面/strata-tp2-rvn.sh';original=json.loads(C.read_text());(O/'original-config.json').write_text(json.dumps(original,indent=2))
base=dict(os.environ)
for k in ['USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT','EXTRA_ENV']:base.pop(k,None)
def stop():
 s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status',timeout=10));assert s['activity']['in_flight']==0
 subprocess.run([S,'stop'],check=True)
def start(e):subprocess.run([S,'start'],env=e,check=True)
try:
 for mode in ['baseline','mode8']:
  stop();env=original.get('env',{})|{'STRATA_DECODE_TIMING':'1'}
  if mode=='mode8':env['STRATA_EXP_MODE']='8'
  e=dict(base,EXTRA_ENV=','.join(k+'='+str(v) for k,v in env.items()));start(e)
  dest=O/mode
  subprocess.run(['python3',str(R/'tools/supply_diag_run.py'),'--context','85000','--out',str(dest)],cwd=R,check=True)
  shutil.copy2(C,dest/'config.json')
  s=json.loads((dest/'summary.json').read_text());print('ACCEPT',mode,json.dumps(s),flush=True)
  if not s['correct'] or s['finish']!='stop':print('NOT PROMOTABLE',mode,flush=True)
finally:
 stop();start(base)
 print('RESTORED',json.loads(C.read_text())==original,flush=True)
