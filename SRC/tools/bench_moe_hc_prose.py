#!/usr/bin/env python3
"""Record and replay real desktop prose windows on the two-card layer split."""
import argparse
import ast
import collections
import json
import os
from pathlib import Path
import subprocess
import sys

from ab_q6_projection import CLIENT, CONFIG, LAUNCHER, ROOT, status
from bench_tp2_context import load_tokenizer


def desktop_tokens(config):
    sys.path.insert(0, str(ROOT / 'terminal'))
    from serve.frontend import ChatTemplate

    source = ast.parse(Path(CLIENT).read_text())
    prompt = next(ast.literal_eval(node.value) for node in source.body
                  if isinstance(node, ast.Assign) and any(
                      isinstance(target, ast.Name) and target.id == 'PROMPT' for target in node.targets))
    tokenizer = Path(config['tokenizer'])
    template = tokenizer / 'chat_template.jinja'
    if not template.is_file():
        template = ROOT / 'terminal/serve/chat_template.jinja'
    text = ChatTemplate(template).render([{'role': 'user', 'content': prompt}])
    return load_tokenizer(str(tokenizer)).encode(text, parse_special=True)


def live_engine_args(config):
    pidfile = ROOT / '.strata-tp2.pid'
    parent = pidfile.read_text().strip()
    children = set()
    for thread in Path(f'/proc/{parent}/task').glob('*/children'):
        try:
            children.update(thread.read_text().split())
        except FileNotFoundError:
            continue
    for child in children:
        proc = Path('/proc') / child
        try:
            if (proc / 'exe').resolve() == Path(config['exe']).resolve():
                return [part for part in (proc / 'cmdline').read_bytes().decode().split('\0')[1:]
                        if part and part != '--serve']
        except OSError:
            continue
    raise RuntimeError('Could not identify the running production engine')


def window_mix(trace):
    lines = trace.read_text().splitlines()
    if not lines or not lines[-1].startswith('END '):
        raise RuntimeError('Trace did not finish')
    return collections.Counter(int(line.split()[2]) for line in lines[2:-1] if line.startswith('W '))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tokens', type=int, default=1200)
    parser.add_argument('--ple-io', choices=('direct', 'mmap', 'ram'),
                        help='Pin the same PLE read mode across the diagnostic arms')
    parser.add_argument('--engine', type=Path, default=ROOT / 'build-cuda13-tests/strata')
    parser.add_argument('--arm', action='append', required=True,
                        help='record, or a replay label followed by comma-separated environment assignments')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trace = out / 'windows.txt'
    prompt = out / 'prompt.tokens.txt'
    config = json.loads(CONFIG.read_text())
    if config['gpu'] != [0, 1] or not args.engine.is_file():
        raise RuntimeError('Expected GPUs 0,1 and an existing diagnostic build')
    initial = status()
    if not initial['loaded'] or initial['activity']['in_flight']:
        raise RuntimeError('Production service must be loaded and idle')
    ids = desktop_tokens(config)
    serialized = ' '.join(map(str, ids)) + '\n'
    if prompt.exists() and prompt.read_text() != serialized:
        raise RuntimeError('Desktop prompt changed since trace setup')
    prompt.write_text(serialized)
    common = live_engine_args(config) + ['--pipeline-windows', '0', '--batch', '0', '--adapt-swaps', '0',
                                         '--adapt-async', '0', '--prompt-cache', '0', '--pcie-frac', '0.25']
    if args.ple_io:
        common += ['--ple-io', args.ple_io]
    base = {**config.get('env', {}), 'CUDA_VISIBLE_DEVICES': '0,1', 'STRATA_ROUTE_TAIL_SKIP': '0'}
    restore = dict(os.environ, USER_ARGS=' '.join(config['user_args']),
                   EXTRA_ENV=','.join(f'{key}={val}' for key, val in config.get('env', {}).items()),
                   P2P_HANDOFF=config.get('env', {}).get('STRATA_P2P_HANDOFF', '0'))
    subprocess.run([LAUNCHER, 'stop'], check=True)
    try:
        for spec in args.arm:
            name, _, settings = spec.partition(':')
            if not name.replace('-', '').isalnum():
                raise ValueError(f'Invalid arm label {name!r}')
            record = name == 'record'
            overlay = dict(item.split('=', 1) for item in settings.split(',') if item)
            runner = [sys.executable, 'tools/verify_window_run.py', '--engine', str(args.engine.resolve()),
                      '--tokens-file', str(prompt), '--mode', 'record' if record else 'replay',
                      '--trace', str(trace), '--max-new', str(args.tokens), '--', *common]
            env = {**base, **overlay}
            (out / f'{name}.json').write_text(json.dumps({'command': runner, 'env': env}, indent=2))
            print(f'Testing {name} with {len(ids)} prompt tokens', flush=True)
            with (out / f'{name}.log').open('w') as log:
                subprocess.run(runner, cwd=ROOT, env={**os.environ, **env}, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            print(f'{name} completed, trace widths {dict(window_mix(trace))}', flush=True)
    finally:
        subprocess.run([LAUNCHER, 'start'], env=restore, check=True)
        print('Production restored', status()['loaded'], flush=True)


if __name__ == '__main__':
    main()
