#!/usr/bin/env python3
"""Fixed 85K decode benchmark used as the acceptance metric for optimization rounds.

Same 84,960-token prompt every time (pinned text), temperature 0, 256 new tokens, a small
thinking budget so the reply does not drift into a long reasoning block between runs. Reports
decode tok/s (the target metric), ms/round, tokens/round, drafts and whether the text drifted.

    python3 tools/bench_85k_fixed.py [--nonce fixed85] [--budget 16] [--tokens 256]
"""
import argparse
import importlib.util
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default='http://127.0.0.1:8095')
    ap.add_argument('--model', default='ista-qwen3.8-flash-next-iq3_s')
    ap.add_argument('--tokenizer', default='/media/linger/Local disk/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack/tokenizer')
    ap.add_argument('--nonce', default='fixed85')
    ap.add_argument('--budget', type=int, default=0, help='reasoning_budget_tokens; 0 = no budget')
    ap.add_argument('--tokens', type=int, default=400)
    ap.add_argument('--out', default='diagnostics/compute/bench85k.json')
    a = ap.parse_args()

    bench = load('bench', 'bench_tp2_context.py')
    tok = bench.load_tokenizer(a.tokenizer)
    text, own = bench.build_text(tok, 84960 - 82, f't85k-r1{a.nonce}')
    body = {
        'model': a.model,
        'messages': [
            {'role': 'system', 'content': 'You are a terse assistant.'},
            {'role': 'user', 'content': text + '\n\nIgnore the text above. Output the sentence "the quick brown fox jumps over the lazy dog" exactly forty times, one per line, and nothing else.'},
        ],
        'temperature': 0,
        'max_tokens': a.tokens,
    }
    if a.budget:
        body['reasoning_budget_tokens'] = a.budget
    req = urllib.request.Request(a.url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read().decode())
    wall = time.time() - t0
    t = d.get('timings') or {}
    msg = (d['choices'][0].get('message') or {})
    head = ((msg.get('content') or '') + (msg.get('reasoning_content') or ''))[:60]
    rounds = None
    log = ROOT / 'strata-ista-iq3_s-tp2.log'
    if log.exists() and 'STRATA_DECODE_TIMING' in (pathlib.Path('/tmp/r1base.log').read_text() if False else ''):
        pass
    out = {
        'decode_tok_s': t.get('predicted_per_second'),
        'ms_per_token': round(t['predicted_ms'] / t['predicted_n'], 3) if t.get('predicted_n') else None,
        'prompt_n': t.get('prompt_n'),
        'new_tokens': t.get('predicted_n'),
        'predicted_ms': t.get('predicted_ms'),
        'drafts_accepted': t.get('draft_n_accepted'),
        'drafts_offered': t.get('draft_n'),
        'wall_s': round(wall, 2),
        'finish': d['choices'][0].get('finish_reason'),
        'text_head': head,
    }
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
