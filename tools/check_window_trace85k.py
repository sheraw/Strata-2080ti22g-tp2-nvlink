#!/usr/bin/env python3
import pathlib,subprocess,json,urllib.request,os,argparse
ap=argparse.ArgumentParser();ap.add_argument('--max-new',type=int,default=32);ap.add_argument('--name',default='window-smoke');a=ap.parse_args()
R=pathlib.Path(__file__).resolve().parents[1];O=R/'diagnostics/compute/replay-corrected'/a.name;O.mkdir(exist_ok=True)
S='/home/linger/桌面/strata-tp2-rvn.sh';C=R/'strata-ista-iq3_s-tp2.json';orig=json.loads(C.read_text());cmd=None
for p in pathlib.Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  if str((p/'exe').resolve())==str(R/'build-cuda13/strata'):cmd=(p/'cmdline').read_bytes().decode().split('\0')[1:-1];break
 except OSError:pass
assert cmd
# Append explicit controls, same in all diagnostic arms; preserve both GPUs and all model/draft allocations.
cmd=[x for x in cmd if x!='--serve']+['--pipeline-windows','0','--batch','0','--adapt-swaps','0','--adapt-async','0','--prompt-cache','0','--pcie-frac','0.25']
base=dict(os.environ);base.update(orig.get('env',{}));base['CUDA_VISIBLE_DEVICES']='0,1';base['STRATA_ROUTE_TAIL_SKIP']='0'
s=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert s['activity']['in_flight']==0
subprocess.run([S,'stop'],check=True)
try:
 for name,mode,arm in [('record','record',0),('reference','replay',0),('candidate','replay',1)]:
  env=dict(base,STRATA_SM75_IQ3_FUSED_GU=str(arm))
  runner=['python3','tools/verify_window_run.py','--engine',str(R/'build-cuda13-tests/strata'),'--tokens-file',str(R/'diagnostics/compute/replay-corrected/window-code85k.tokens.txt'),'--mode',mode,'--trace',str(O/'windows.txt'),'--max-new',str(a.max_new),'--',*cmd]
  (O/(name+'-command.json')).write_text(json.dumps({'args':runner,'env':{k:v for k,v in env.items() if k.startswith('STRATA_') or k=='CUDA_VISIBLE_DEVICES'}},indent=2))
  with (O/(name+'.log')).open('w') as f:r=subprocess.run(runner,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
  print(name,'exit',r.returncode,flush=True)
  if r.returncode:break
finally:
 clean=dict(os.environ)
 for k in ['EXTRA_ENV','USER_ARGS','PIPELINE_WINDOWS','OVERLAP','P2P_HANDOFF','KV_RESIDENT']:clean.pop(k,None)
 subprocess.run([S,'start'],env=clean,check=True)
 print('RESTORED',json.loads(C.read_text())==orig,flush=True)
