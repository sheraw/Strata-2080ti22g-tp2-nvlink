#!/usr/bin/env python3
"""Bounded replica of the desktop prose prompt: ms/round, tokens/round, drafts."""
import argparse, json, re, time, pathlib, urllib.request, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument('--max-tokens', type=int, default=512)
ap.add_argument('--prompt', default='介绍一下广义相对论，篇幅要稍微长一些')
ap.add_argument('--temperature', type=float, default=0.7)
ap.add_argument('--out', default='diagnostics/compute/prose-bench.json')
a = ap.parse_args()
log = ROOT / 'strata-ista-iq3_s-tp2.log'
start = log.stat().st_size
body = {'model': 'ista-qwen3.8-flash-next-iq3_s', 'messages': [{'role': 'user', 'content': a.prompt}],
        'temperature': a.temperature, 'max_tokens': a.max_tokens, 'stream': False}
req = urllib.request.Request('http://127.0.0.1:8095/v1/chat/completions', data=json.dumps(body).encode(),
                             headers={'Content-Type': 'application/json'})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=3600) as r:
    d = json.loads(r.read().decode())
wall = time.perf_counter() - t0
t = d.get('timings') or {}
with log.open('rb') as f:
    f.seek(start)
    delta = f.read().decode(errors='replace')
rows = re.findall(r'(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window', delta)
n = sum(int(x[0]) for x in rows)
out = {'wall_s': round(wall, 2), 'predicted_n': t.get('predicted_n'), 'predicted_ms': t.get('predicted_ms'),
       'decode_tok_s': t.get('predicted_per_second'), 'drafts_accepted': t.get('draft_n_accepted'),
       'drafts_offered': t.get('draft_n'), 'finish': d['choices'][0].get('finish_reason')}
if n:
    out['rounds'] = n
    out['ms_round'] = round(sum(int(x[0]) * float(x[3]) for x in rows) / n, 2)
    out['tokens_round'] = round(sum(int(x[0]) * float(x[2]) for x in rows) / n, 2)
    out['avg_T'] = round(sum(int(x[0]) * float(x[1]) for x in rows) / n, 2)
pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
print(json.dumps(out, ensure_ascii=False))
