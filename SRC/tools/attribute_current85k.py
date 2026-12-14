#!/usr/bin/env python3
"""Measure one pinned 85K counting workload with timing, then GPU interval sampling; restore config."""
import pathlib,json,subprocess,os,urllib.request
R=pathlib.Path(__file__).resolve().parents[1]; O=R/'diagnostics/compute/current85k-attribution';O.mkdir(exist_ok=True)
C=R/'strata-ista-iq3_s-tp2.json';L=R/'strata-ista-iq3_s-tp2.log';S='/home/linger/桌面/strata-tp2-rvn.sh'
original=C.read_bytes();(O/'original-config.json').write_bytes(original)
def idle():
 s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status',timeout=10));assert s['activity']['in_flight']==0;return s
idle()
def stop():idle();subprocess.run([S,'stop'],check=True)
def launch(env):subprocess.run([S,'start'],env=env,check=True)
base=dict(os.environ)
for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:base.pop(k,None)
orig_env=json.loads(original).get('env',{})
try:
 for mode,extra in [('timing',{'STRATA_DECODE_TIMING':'1'}),('sample',{'STRATA_DECODE_TIMING':'1','STRATA_COMPUTE_SAMPLE':'1'})]:
  stop();env=dict(base);env['EXTRA_ENV']=','.join(f'{k}={v}' for k,v in (orig_env|extra).items());launch(env)
  start=L.stat().st_size
  cmd=['python3',str(R/'tools/bench_tp2_context.py'),'--targets','85000','--max-tokens','1024','--nonce','measure-current-85k-200k','--model','ista-qwen3.8-flash-next-iq3_s','--tokenizer','/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack/tokenizer','--out',str(O/(mode+'.json'))]
  subprocess.run(cmd,cwd=R,check=True)
  with L.open('rb') as f:f.seek(start);(O/(mode+'.log')).write_bytes(f.read())
  print('SAVED',mode,flush=True)
finally:
 stop();launch(base)
 # The launcher's normal defaults should reproduce the original production config.
 current=json.loads(C.read_bytes());old=json.loads(original)
 print('RESTORED_CONFIG_EQUAL',current==old,flush=True)
 if current!=old:print('CONFIG_DIFF',current,old,flush=True)
 print('RESTORED_STATUS',idle(),flush=True)
