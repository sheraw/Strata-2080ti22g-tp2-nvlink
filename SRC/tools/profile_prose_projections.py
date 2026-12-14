#!/usr/bin/env python3
"""Profile the desktop prose request on a diagnostic build; restore production."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.request

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--candidate', action='store_true')
args = parser.parse_args()

root = Path(__file__).resolve().parents[1]
config = root / 'strata-ista-iq3_s-tp2.json'
cfg = json.loads(config.read_text())
launcher = '/home/linger/桌面/strata-tp2-rvn.sh'
out = Path(tempfile.mkdtemp(prefix='projection-prose-', dir=root / 'diagnostics/compute'))
print(out, flush=True)

def status():
    with urllib.request.urlopen('http://127.0.0.1:8095/v1/status', timeout=4) as r:
        return json.load(r)

assert status()['activity']['in_flight'] == 0
assert cfg['gpu'] == [0, 1]
binary = root / 'build-cuda13-tests/strata'
assert binary.is_file()
restore = dict(os.environ, USER_ARGS=' '.join(cfg['user_args']),
               EXTRA_ENV=','.join(f'{k}={v}' for k, v in cfg['env'].items()))
diag = cfg | {'exe': str(binary), 'log': str(out / 'engine.log'),
              'env': cfg['env'] | {'STRATA_PROJECTION_TIMING': '1', 'STRATA_DECODE_TIMING': '1'}}
if args.candidate:
    diag['env'].update(STRATA_SM75_Q6_PROJECTION='1', STRATA_DISPATCH_REPORT=str(out / 'dispatch.json'))
p = out / 'config.json'
p.write_text(json.dumps(diag, indent=2))
subprocess.run([launcher, 'stop'], check=True)
child = None
try:
    with (out / 'server.log').open('w') as log:
        child = subprocess.Popen(['python3', 'terminal/serve/server.py', '--engine', 'strata',
                                  '--config', str(p), '--host', '127.0.0.1', '--port', '8095',
                                  '--parallel', '1'], cwd=root, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(300):
            if child.poll() is not None:
                raise RuntimeError('diagnostic server exited')
            try:
                if status()['loaded']:
                    break
            except OSError:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('diagnostic readiness timeout')
        with (out / 'client.log').open('w') as log:
            env = dict(os.environ, MAX_TOKENS='2000')
            env.pop('THINKING_BUDGET', None)
            subprocess.run(['python3', '/home/linger/桌面/testqwenflash.py'],
                           env=env, stdout=log, stderr=subprocess.STDOUT, timeout=420, check=True)
        (out / 'status.json').write_text(json.dumps(status(), indent=2))
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(30)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    subprocess.run([launcher, 'start'], env=restore, check=True)
    assert cfg == json.loads(config.read_text()) and status()['loaded']
    print('RESTORED', flush=True)
