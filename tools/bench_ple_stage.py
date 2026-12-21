#!/usr/bin/env python3
"""Compare explicit PLE read modes on the current dual-GPU desktop setup."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from bench_tp2_parallel_prose import CONFIG, LAUNCHER, ROOT, status, test_arm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True, help='Diagnostic engine with stage timing')
    parser.add_argument('--tokens', type=int, default=2000)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    base = json.loads(CONFIG.read_text())
    if base['gpu'] != [0, 1] or str(base.get('layer_split')) != '24':
        raise RuntimeError('Expected fixed 24/24 layer split on GPU 0,1')
    if not status()['loaded'] or status()['activity']['in_flight']:
        raise RuntimeError('Current service must be loaded and idle')
    if any('--ple-io' in base.get(k, []) for k in ('args', 'user_args')):
        raise RuntimeError('Remove conflicting PLE option from the benchmark base config')
    out = Path(tempfile.mkdtemp(prefix='ple-stage-', dir=ROOT / 'diagnostics'))
    print(out, flush=True)
    (out / 'original-config.json').write_text(json.dumps(base, indent=2))
    restore = dict(os.environ, ENGINE=base['exe'], USER_ARGS=' '.join(base['user_args']),
                   EXTRA_ENV=','.join(f'{k}={v}' for k, v in base['env'].items()))
    subprocess.run([LAUNCHER, 'stop'], check=True)
    try:
        for mode, moe in (('direct', '0'), ('ram', '0'), ('ram', '1')):
            env = {**base['env'], 'STRATA_DECODE_TIMING': '1', 'STRATA_STAGE_TIMING': '1',
                   'STRATA_SM75_MOE_FUSED': moe}
            config = {**base, 'exe': str(args.engine.resolve()),
                      'args': [*base['args'], '--ple-io', mode], 'env': env}
            test_arm(f'{mode}-moe-{moe}', config, out, args.tokens, args.repeats)
    finally:
        subprocess.run([LAUNCHER, 'start'], env=restore, check=True)
        state = status()
        print('Production restored', state.get('loaded'), state.get('activity'), flush=True)
        if json.loads(CONFIG.read_text()) != base:
            raise RuntimeError('Restored launch config differs from the original')


if __name__ == '__main__':
    main()
