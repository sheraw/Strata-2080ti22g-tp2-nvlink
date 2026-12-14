#!/usr/bin/env python3
"""Replay the exact serial CUDA-graph trace under Nsight, collecting a short node-level timeline."""
import argparse, json, os, pathlib, subprocess, sys, tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--trace',type=pathlib.Path,required=True);p.add_argument('--arm',default='base',choices=('base','moe'));p.add_argument('--keep-limit',type=int,default=100);a=p.parse_args()
cfg=json.loads((ROOT/'strata-ista-iq3_s-tp2.json').read_text()); trace=(ROOT/a.trace).resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
ids=(out/'prompt.tokens.txt'); import importlib.util
s=importlib.util.spec_from_file_location('bm',ROOT/'tools/bench_moe_hc_prose.py');bm=importlib.util.module_from_spec(s);s.loader.exec_module(bm)
serial=' '.join(map(str,bm.desktop_tokens(cfg)))+'\n'
if ids.exists() and ids.read_text()!=serial:raise RuntimeError('Desktop prompt token mismatch')
ids.write_text(serial)
orig=json.loads((ROOT/'diagnostics/moe-locked-abba-9dedquuw/record.json').read_text())['command']; engine_args=orig[orig.index('--')+1:]
env={**cfg['env'],'CUDA_VISIBLE_DEVICES':'0,1','STRATA_ROUTE_TAIL_SKIP':'0','STRATA_SM75_IQ3_FUSED_GU':'0','STRATA_HC_FUSED_T1':'0','STRATA_SM75_MOE_FUSED':'1' if a.arm=='moe' else '0'}
runner=[sys.executable,'tools/verify_window_run.py','--engine',str((ROOT/'build-cuda13-tests/strata').resolve()),'--tokens-file',str(ids),'--mode','replay','--trace',str(trace),'--max-new','1200','--',*engine_args]
restore={'EXTRA_ENV':','.join(f'{k}={v}' for k,v in cfg['env'].items()),'USER_ARGS':' '.join(cfg['user_args']),'PLE_LOCK':'0'}
with (out/'command.json').open('w') as f:json.dump({'runner':runner,'env':env},f,indent=2)
# nsys node trace significantly increases residency; keep only the first interval, one profile at a time.
prefix=[sys.executable,'-c','import runpy,sys; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")']
script=f'''
import json, os, subprocess, sys, time
from pathlib import Path
from bench_tp2_parallel_prose import LAUNCHER, ROOT, status
from ab_q6_projection import CONFIG
cfg=json.loads(CONFIG.read_text()); assert status()['loaded'] and status()['activity']['in_flight']==0
out=Path({str(out)!r}); env={env!r}; runner={runner!r}
restore={restore!r}; subprocess.run([LAUNCHER,'stop'],check=True)
try:
 p=subprocess.Popen([sys.executable,'tools/verify_window_run.py','--engine',str(ROOT/'build-cuda13-tests/strata'),'--tokens-file',runner[runner.index('--tokens-file')+1],'--mode','replay','--trace',runner[runner.index('--trace')+1],'--max-new','1200','--',*runner[runner.index('--')+1:]],cwd=ROOT,env={{**os.environ,**env,'STRATA_VERIFY_WINDOW_REPLAY':str(out/'nsys-trace.txt'),'STRATA_VERIFY_WINDOW_RECORD':''}},stdout=(out/'unprofiled.log').open('w'),stderr=subprocess.STDOUT)
 # This wrapper is intentionally unused; outer runner below owns profiler control.
 raise RuntimeError('use direct nsys profile command')
finally:
 if 'p' in locals() and p.poll() is None:p.kill();p.wait()
 subprocess.run([LAUNCHER,'start'],env=dict(os.environ,**restore),check=True)
'''
# Build a utility invocation consumed by an outer script that safely restores the service.
print(json.dumps({'engine_args':engine_args,'runner':runner,'env':env,'config':cfg,'out':str(out),'trace':str(trace)},indent=2))
