#!/usr/bin/env python3
"""Compare the desktop stream client on layer split and the two-GPU sFNX prototype."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import urllib.error

from ab_q6_projection import CONFIG, LAUNCHER, ROOT, run_script, status, wait_ready


def option(args, key):
    return args[args.index(key) + 1]


def test_arm(name, config, out, tokens, repeats):
    directory = out / name
    directory.mkdir()
    config = {**config, 'log': str(directory / 'engine.log')}
    config_path = directory / 'config.json'
    config_path.write_text(json.dumps(config, indent=2))
    print(f'Starting {name}', flush=True)
    with (directory / 'server.log').open('w') as log:
        server = subprocess.Popen(
            [sys.executable, 'terminal/serve/server.py', '--engine', 'strata',
             '--config', str(config_path), '--host', '127.0.0.1', '--port', '8095',
             '--parallel', '1'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
        try:
            startup = wait_ready(server, timeout=720)
            (directory / 'startup.json').write_text(json.dumps(startup, indent=2))
            warm = directory / 'warmup'
            warm.mkdir()
            run_script(160, warm)
            for index in range(repeats):
                request = directory / f'run-{index + 1}'
                request.mkdir()
                row = run_script(tokens, request)
                current = status()
                (request / 'status.json').write_text(json.dumps(current, indent=2))
                row['server'] = current.get('last_timings') or {}
                if not row['decode_tok_s'] or row['server'].get('predicted_n') != row['tokens']:
                    raise RuntimeError(f'{name} missing matching client/server timing')
                lines = (directory / 'engine.log').read_text(errors='replace').splitlines()
                pattern = 'ms a round)' if config.get('split_engine_note') else 'strata decode timing:'
                row['round_timing'] = next((line for line in reversed(lines) if pattern in line), None)
                if config.get('env', {}).get('STRATA_STAGE_TIMING') == '1':
                    row['stage_timing'] = next((line for line in reversed(lines) if 'strata stage timing:' in line), None)
                row['arm'] = name
                print(json.dumps(row, ensure_ascii=False), flush=True)
                (request / 'result.json').write_text(json.dumps(row, indent=2))
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(35)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
            # The engine is a child in the same process group if its parent exited early.
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=4000)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--ram-gib', type=int, default=30)
    parser.add_argument('--arms', choices=('layer', 'tensor'), nargs='+', default=['tensor', 'layer'])
    args = parser.parse_args()
    base = json.loads(CONFIG.read_text())
    if base['gpu'] != [0, 1]:
        raise RuntimeError('Expected GPUs 0,1 in production config')
    prod = Path(base['exe'])
    tensor_exe = ROOT / 'build-split4/src/split/strata-split-2'
    if not all(p.is_file() for p in (prod, tensor_exe)):
        raise RuntimeError('Missing comparison binaries')
    draft = base['user_args']
    omit = {'args', 'env', 'user_args', 'drafting', 'exe'}
    tensor = {k: v for k, v in base.items() if k not in omit}
    tensor.update(exe=str(tensor_exe), split_engine_note='TP2 RAM residency benchmark',
                  args=['--native', option(base['args'], '--native'), '--draft', 'dflash2',
                        '--draft-model', option(draft, '--draft-model'),
                        '--draft-vocab', option(draft, '--mtp-draft-vocab'),
                        '--spec', option(draft, '--spec'),
                        '--max-context', option(base['args'], '--max-context'),
                        '--lookup', '15', '--batch', '1'],
                  env={'FNX_ARENA': '0', 'FNX_EXPERT_RAM_GIB': str(args.ram_gib),
                       'FNX_DF2_CONF': option(draft, '--draft-conf'),
                       'FNX_KV8': '1', 'FNX_RING_F32': '1'})
    layer = {**base, 'env': {**base['env'], 'STRATA_DECODE_TIMING': '1'}}
    try:
        initial = status()
    except urllib.error.URLError:
        initial = None
    if initial and initial.get('activity', {}).get('in_flight'):
        raise RuntimeError('Production requests in flight')
    out = Path(tempfile.mkdtemp(prefix='tp2-parallel-prose-', dir=ROOT / 'diagnostics'))
    print(f'Logs in {out}', flush=True)
    restore = dict(os.environ, USER_ARGS=' '.join(draft),
                   EXTRA_ENV=','.join(f'{k}={v}' for k, v in base['env'].items()))
    try:
        subprocess.run([LAUNCHER, 'stop'], check=True)
        for arm in args.arms:
            test_arm(arm, {'layer': layer, 'tensor': tensor}[arm], out, args.tokens, args.repeats)
    finally:
        subprocess.run([LAUNCHER, 'start'], env=restore, check=True)
        restored = status()
        print('Production restored', restored.get('loaded'), restored.get('activity'), flush=True)


if __name__ == '__main__':
    main()
