#!/usr/bin/env python3
"""Bounded DFlash2/MTP serial/MTP pipeline comparison; restore original config in finally."""
import json,os,pathlib,re,shutil,subprocess,time,urllib.request
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'diagnostics/mtp-pipeline';OUT.mkdir(parents=True,exist_ok=True)
CFG=ROOT/'strata-ista-iq3_s-tp2.json';LOG=ROOT/'strata-ista-iq3_s-tp2.log'
SCRIPT='/home/linger/桌面/strata-tp2-rvn.sh'
def status():
 return json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status',timeout=10))
def stop():
 assert status()['activity']['in_flight']==0,'Active request; refusing stop'
 subprocess.run([SCRIPT,'stop'],check=True)
def start(env):subprocess.run([SCRIPT,'start'],check=True,env=env)
assert status()['activity']['in_flight']==0
original=CFG.read_bytes();(OUT/'original-config.json').write_bytes(original)
shutil.copy2(LOG,OUT/'original.log')
base=dict(os.environ)
for k in ['EXTRA_ENV','DRAFTING','MTP_DIR','PIPELINE_WINDOWS','SPEC','OVERLAP','P2P_HANDOFF']:base.pop(k,None)
try:
 for mode in ['dflash2','mtp-serial','mtp-pipeline']:
  stop();env=dict(base,EXTRA_ENV='STRATA_DECODE_TIMING=1',SPEC='6',DRAFTING='dflash2')
  if mode!='dflash2':env.update(DRAFTING='mtp',MTP_DIR='/media/linger/Local disk/models/mtp/rt',EXTRA_ENV='STRATA_DECODE_TIMING=1,STRATA_MTP_STAGE0=1',PIPELINE_WINDOWS='2' if mode=='mtp-pipeline' else '0')
  start(env)
  target=OUT/mode;target.mkdir(exist_ok=True)
  shutil.copy2(CFG,target/'config.json')
  subprocess.run(['python3',str(ROOT/'tools/supply_diag_run.py'),'--out',str(target)],cwd=ROOT,check=True)
  shutil.copy2(LOG,target/'full.log')
  result=json.loads((target/'summary.json').read_text())
  rows=re.findall(r'(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window',(target/'request.log').read_text())
  n=sum(int(r[0]) for r in rows)
  result['rounds']=n
  if n:
   result['ms_round']=sum(int(a)*float(d) for a,b,c,d in rows)/n
   result['actual_T']=sum(int(a)*float(b) for a,b,c,d in rows)/n
  (target/'result.json').write_text(json.dumps(result,indent=2))
  print('RESULT',mode,json.dumps(result),flush=True)
  if not result['correct'] or result['finish']!='stop':raise RuntimeError('Correctness failed')
finally:
 try:stop()
 except Exception as e:print('Restore stop failed',repr(e),flush=True);raise
 # Restore exact config and start directly, preserving original serving defaults.
 CFG.write_bytes(original)
 with LOG.open('wb') as f:
  child=subprocess.Popen(['python3',str(ROOT/'terminal/serve/server.py'),'--engine','strata','--config',str(CFG),'--host','127.0.0.1','--port','8095','--parallel','1'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 (ROOT/'.strata-tp2.pid').write_text(str(child.pid)+'\n')
 print('RESTORE started',child.pid,flush=True)
