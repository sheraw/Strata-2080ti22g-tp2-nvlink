#!/usr/bin/env python3
"""One fixed code task, optionally after the existing fixed 85K context filler.
Save full payload, response, timing and per-layer evidence; no sampling tuning.
"""
import argparse, importlib.util, json, pathlib, urllib.request, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
def load(name,file):
 s=importlib.util.spec_from_file_location(name,ROOT/'tools'/file);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--context',type=int,default=0);ap.add_argument('--log',default=str(ROOT/'strata-ista-iq3_s-tp2.log'));a=ap.parse_args()
out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
code=load('code','agent_round_bench.py');bench=load('bench','bench_tp2_context.py')
text=code.PROMPT
if a.context:
 tok=bench.load_tokenizer('/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack/tokenizer')
 filler,_=bench.build_text(tok,a.context-len(tok.encode(text))-60,'supply-fixed')
 text='Reference material:\n'+filler+'\nEnd of reference material. Solve this code task:\n'+text
payload={'model':'ista-qwen3.8-flash-next-iq3_s','messages':[{'role':'user','content':text}],'temperature':0,'max_tokens':2500,'stream':False}
(out/'request.json').write_text(json.dumps(payload,ensure_ascii=False))
log=pathlib.Path(a.log); start=log.stat().st_size
before=json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'));assert before['activity']['in_flight']==0
req=urllib.request.Request('http://127.0.0.1:8095/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
t=time.perf_counter()
with urllib.request.urlopen(req,timeout=1800) as r:response=json.load(r)
wall=time.perf_counter()-t
(out/'response.json').write_text(json.dumps(response,ensure_ascii=False,indent=2))
with log.open('rb') as f:f.seek(start);delta=f.read().decode(errors='replace')
(out/'request.log').write_text(delta)
choice=response['choices'][0];ok,why=code.passes(choice['message'].get('content') or '')
summary={'wall_s':wall,'finish':choice['finish_reason'],'correct':ok,'check':why,'timings':response.get('timings'),'usage':response.get('usage')}
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False),flush=True)
