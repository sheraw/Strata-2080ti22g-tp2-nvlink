#!/usr/bin/env python3
"""A/B the opt-in sm75 Q6 projection (STRATA_SM75_Q6_PROJECTION) on the desktop prose request.

One arm per service start, because the toggle is read once per process.  The arms differ in
nothing else: same pack, same expert profile, same drafter, same prompt, same temperature,
same output length.  Two clients:
  script -- the user's /home/linger/桌面/testqwenflash.py, unchanged (MAX_TOKENS only)
  seed   -- the same request plus a fixed seed, so both arms emit the same tokens and the
            same verify windows; that removes the sampling noise from the comparison.

  python3 tools/ab_q6_projection.py --run prod:script q6-0:script q6-1:script q6-0:seed q6-1:seed q6-1:seed q6-0:seed
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = '/home/linger/桌面/strata-tp2-rvn.sh'
CONFIG = ROOT / 'strata-ista-iq3_s-tp2.json'
CLIENT = '/home/linger/桌面/testqwenflash.py'
BASE = 'http://127.0.0.1:8095'
MODEL = 'ista-qwen3.8-flash-next-iq3_s'
PROMPT = '介绍一下广义相对论，篇幅要稍微长一些'
TEMPERATURE = 0.7
SEED = 4242

ARMS = {
    'prod': (ROOT / 'build-cuda13/strata', {}),
    'q6-0': (ROOT / 'build-cuda13-tests/strata', {'STRATA_SM75_Q6_PROJECTION': '0'}),
    'q6-1': (ROOT / 'build-cuda13-tests/strata', {'STRATA_SM75_Q6_PROJECTION': '1'}),
}


def status():
    with urllib.request.urlopen(BASE + '/v1/status', timeout=10) as r:
        return json.loads(r.read().decode())


def wait_ready(child, timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        if child.poll() is not None:
            raise RuntimeError(f'server exited with {child.returncode}')
        try:
            st = status()
            if st.get('loaded') and not st.get('activity', {}).get('in_flight'):
                return st
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        time.sleep(2)
    raise RuntimeError('server not ready in time')


def post(path, body, timeout=900, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    return urllib.request.urlopen(req, timeout=timeout)


def warmup():
    text = 'the quick brown fox jumps over the lazy dog. ' * 40
    body = {'model': MODEL, 'temperature': 0, 'max_tokens': 48,
            'messages': [{'role': 'user', 'content': text + '\n\nRepeat that sentence ten times.'}]}
    with post('/v1/chat/completions', body) as r:
        r.read()


def gpu_state():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,temperature.gpu,power.draw,clocks.sm',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
    return [line.strip() for line in out.strip().splitlines()[:2]]


def run_script(tokens, outdir):
    env = dict(os.environ, MAX_TOKENS=str(tokens))
    env.pop('THINKING_BUDGET', None)
    log = outdir / 'client.log'
    with log.open('w') as f:
        subprocess.run([sys.executable, CLIENT], env=env, stdout=f, stderr=subprocess.STDOUT,
                       timeout=1800, check=True)
    text = log.read_text(errors='replace')
    def grab(pattern, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    return {
        'client': 'script',
        'tokens': grab(r'输出 Token\s*:\s*(\d+)', int),
        'decode_s': grab(r'纯 Decode 生成时间\s*:\s*([\d.]+)'),
        'decode_tok_s': grab(r'真实 Decode Speed\s*:\s*([\d.]+)'),
        'ttft_s': grab(r'首 Token 延迟 TTFT\s*:\s*([\d.]+)'),
        'text_sha': hashlib.sha256(text.encode()).hexdigest()[:16],
        'log': str(log),
    }


def run_seed(tokens, outdir, greedy=False):
    if greedy:
        body = {'model': MODEL, 'max_tokens': tokens, 'stream': True,
                'stream_options': {'include_usage': True},
                'messages': [{'role': 'user', 'content': PROMPT}]}
    else:
        body = {'model': MODEL, 'temperature': TEMPERATURE, 'top_p': 0.9, 'top_k': 40, 'seed': SEED,
                'max_tokens': tokens, 'stream': True, 'stream_options': {'include_usage': True},
                'messages': [{'role': 'user', 'content': PROMPT}]}
    chunks, usage, first, last, start = [], None, None, None, time.perf_counter()
    with post('/v1/chat/completions', body) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data: '):
                continue
            payload = line[6:]
            if payload == '[DONE]':
                break
            obj = json.loads(payload)
            if obj.get('usage'):
                usage = obj['usage']
            for ch in obj.get('choices') or []:
                d = ch.get('delta') or {}
                piece = (d.get('reasoning_content') or '') + (d.get('content') or '')
                if not piece:
                    continue
                now = time.perf_counter()
                first = first or now
                last = now
                chunks.append(piece)
    text = ''.join(chunks)
    (outdir / 'answer.txt').write_text(text)
    decode = (last - first) if first else None
    n = usage.get('completion_tokens') if usage else None
    return {
        'client': 'greedy' if greedy else 'seed',
        'tokens': n,
        'decode_s': round(decode, 3) if decode else None,
        'decode_tok_s': round(n / decode, 2) if n and decode and decode > 0 else None,
        'ttft_s': round((first - start), 3) if first else None,
        'text_sha': hashlib.sha256(text.encode()).hexdigest()[:16],
        'prompt_tokens': usage.get('prompt_tokens') if usage else None,
        'answer': str(outdir / 'answer.txt'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', nargs='+', default=['q6-0:seed', 'q6-1:seed', 'q6-1:seed', 'q6-0:seed'])
    ap.add_argument('--tokens', type=int, default=4000)
    ap.add_argument('--out', default=None)
    ap.add_argument('--timing', action='store_true', help='add STRATA_PROJECTION_TIMING=1 to every arm')
    args = ap.parse_args()

    stamp = time.strftime('%Y%m%d-%H%M%S')
    outdir = Path(args.out) if args.out else ROOT / 'diagnostics' / 'ab_q6' / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads(CONFIG.read_text())
    base_env = dict(base_cfg.get('env') or {})
    results = []

    print(f'out {outdir}', flush=True)
    try:
        _sequence(args, outdir, base_cfg, base_env, stamp, results)
    finally:
        subprocess.run([LAUNCHER, 'stop'], check=False, capture_output=True)
        subprocess.run([LAUNCHER, 'start'], check=True)
        st = status()
        print('RESTORED production:', st.get('loaded'), flush=True)


def _sequence(args, outdir, base_cfg, base_env, stamp, results):
    for spec in args.run:
        name, _, client = spec.partition(':')
        client = client or 'seed'
        exe, overlay = ARMS[name]
        arm_dir = outdir / f'{stamp}-{name}-{client}'
        arm_dir.mkdir(parents=True, exist_ok=True)
        env = base_env | overlay
        if args.timing:
            env = env | {'STRATA_PROJECTION_TIMING': '1', 'STRATA_DECODE_TIMING': '1'}
        cfg = base_cfg | {'exe': str(exe), 'log': str(arm_dir / 'engine.log'), 'env': env}
        cfg_path = arm_dir / 'config.json'
        cfg_path.write_text(json.dumps(cfg, indent=2))

        subprocess.run([LAUNCHER, 'stop'], check=False, capture_output=True)
        print(f'== {name}/{client}: {exe.name} env={overlay or base_env} -> {arm_dir}', flush=True)
        clocks_before = gpu_state()
        with (arm_dir / 'server.log').open('w') as log:
            child = subprocess.Popen([sys.executable, 'terminal/serve/server.py', '--engine', 'strata',
                                      '--config', str(cfg_path), '--host', '127.0.0.1', '--port', '8095',
                                      '--parallel', '1'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            t_ready = time.perf_counter()
            wait_ready(child)
            ready_s = time.perf_counter() - t_ready
            warmup()
            time.sleep(3)
            clocks_run = gpu_state()
            t0 = time.perf_counter()
            if client == 'script':
                res = run_script(args.tokens, arm_dir)
            else:
                res = run_seed(args.tokens, arm_dir, greedy=(client == 'greedy'))
            res['wall_s'] = round(time.perf_counter() - t0, 2)
            res['ready_s'] = round(ready_s, 1)
            res['arm'] = name
            res['overlay'] = overlay
            time.sleep(2)
            st = status()
            res['server'] = st.get('last_timings')
            res['clocks_before'] = clocks_before
            res['clocks_run'] = clocks_run
            res['clocks_after'] = gpu_state()
            (arm_dir / 'status.json').write_text(json.dumps(st, indent=2))
            text_out = ''.join(p.read_text(errors='replace')
                               for p in (arm_dir / 'engine.log', arm_dir / 'server.log') if p.is_file())
            done = re.findall(r'\[strata\] done:.*', text_out)
            res['engine_done'] = done[-1] if done else None
            results.append(res)
            print(json.dumps(res, ensure_ascii=False), flush=True)
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(60)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            (outdir / 'results.json').write_text(json.dumps(results, indent=2))

    (outdir / 'results.json').write_text(json.dumps(results, indent=2))
    print('\n| arm | client | tokens | decode s | tok/s | ttft | rounds? |', flush=True)
    print('|---|---|---|---|---|---|---|', flush=True)
    for r in results:
        print(f"| {r['arm']} | {r['client']} | {r['tokens']} | {r['decode_s']} | {r['decode_tok_s']} | "
              f"{r['ttft_s']} | {r.get('engine_done')} |", flush=True)



if __name__ == '__main__':
    main()
