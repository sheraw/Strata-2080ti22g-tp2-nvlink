#!/usr/bin/env python3
"""Enable only IQ3 GU and measure a real code task; leave normal integrated service running."""
import json,pathlib,subprocess,urllib.request,os
R=pathlib.Path(__file__).resolve().parents[1];S='/home/linger/桌面/strata-tp2-rvn.sh';O=R/'diagnostics/compute/replay-corrected/integrated-iq3';O.mkdir(exist_ok=True)
s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
subprocess.run([S,'stop'],check=True)
e=dict(os.environ)
for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:e.pop(k,None)
e['EXTRA_ENV']='STRATA_EXPDEC=1,STRATA_SM75_EXPDEC_GU_TYPE=22,STRATA_SM75_IQ3_FUSED_GU=1,STRATA_DECODE_TIMING=1'
try:
 subprocess.run([S,'start'],env=e,check=True)
 subprocess.run(['python3','tools/supply_diag_run.py','--context','85000','--out',str(O/'code85k')],cwd=R,check=True)
finally:
 s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
 subprocess.run([S,'stop'],check=True)
 e.pop('EXTRA_ENV',None);subprocess.run([S,'start'],env=e,check=True)
 print('FINAL_CONFIG',json.loads((R/'strata-ista-iq3_s-tp2.json').read_text()),flush=True)
