#!/usr/bin/env python3
"""Offline, one cold GEN over the engine stdin protocol. Starts no HTTP service."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--engine', required=True)
    ap.add_argument('--tokens-file', type=Path, required=True)
    ap.add_argument('--mode', choices=('record', 'replay'), required=True)
    ap.add_argument('--trace', type=Path, required=True)
    ap.add_argument('--max-new', type=int, default=2500)
    ap.add_argument('engine_args', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    text = a.tokens_file.read_text()
    ids = [int(t) for t in re.split(r'[\s,]+', text.strip()) if t]
    if not ids or min(ids) < 0 or max(ids) >= 2**31 or a.max_new < 1:
        ap.error('tokens must be nonempty nonnegative int32 IDs; max-new must be positive')
    if a.mode == 'record' and a.trace.exists():
        ap.error('record trace already exists; choose a new path')
    args = a.engine_args[1:] if a.engine_args[:1] == ['--'] else a.engine_args
    env = dict(os.environ)
    env.pop('STRATA_VERIFY_WINDOW_RECORD', None)
    env.pop('STRATA_VERIFY_WINDOW_REPLAY', None)
    env['STRATA_VERIFY_WINDOW_' + a.mode.upper()] = str(a.trace.resolve())
    # Resource/model/split/drafter settings are explicit engine arguments, shared by both arms.
    proc = subprocess.Popen([a.engine, *args, '--serve'], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
    sent = done = False
    try:
        for line in proc.stdout:
            print(line, end='', flush=True)
            if line.startswith('READY ') and not sent:
                proc.stdin.write('GEN ' + str(a.max_new) + ' temperature=0 ' + ','.join(map(str, ids)) + '\n')
                proc.stdin.flush()
                sent = True
            elif line.startswith('DONE '):
                done = True
                proc.stdin.write('QUIT\n')
                proc.stdin.flush()
            elif line.startswith('ERR '):
                break
        if not done:
            raise RuntimeError('engine did not complete the diagnostic GEN')
        rc = proc.wait()
        if rc:
            raise RuntimeError(f'engine exit {rc}')
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


if __name__ == '__main__':
    main()
