#!/usr/bin/env python3
"""Try drafter-window variants on the prose task; restore the original desktop service at the end."""
import json, os, pathlib, subprocess, urllib.request, time
R = pathlib.Path(__file__).resolve().parents[1]
S = '/home/linger/桌面/strata-tp2-rvn.sh'
C = R / 'strata-ista-iq3_s-tp2.json'
O = R / 'diagnostics/compute/prose-arms'
O.mkdir(exist_ok=True)
orig = json.loads(C.read_text())
base = dict(os.environ)
for k in ['EXTRA_ENV', 'USER_ARGS', 'PIPELINE_WINDOWS', 'OVERLAP', 'P2P_HANDOFF', 'KV_RESIDENT']:
    base.pop(k, None)
s = json.load(urllib.request.urlopen('http://127.0.0.1:8095/v1/status'))
assert s['activity']['in_flight'] == 0
subprocess.run([S, 'stop'], check=True)
arms = [
    ('base', ''),
    ('spec8', '--spec 8 --draft-cap 8'),
    ('conf25', '--draft-conf 0.25'),
    ('spec8conf25', '--spec 8 --draft-cap 8 --draft-conf 0.25'),
]
try:
    for name, extra in arms:
        e = dict(base, EXTRA_ENV='STRATA_DECODE_TIMING=1')
        if extra:
            e['USER_ARGS'] = extra
        subprocess.run([S, 'start'], env=e, check=True)
        r = subprocess.run(['python3', str(R / 'tools/bench_prose.py'), '--max-tokens', '512',
                            '--out', str(O / f'{name}.json')], cwd=R, capture_output=True, text=True)
        (O / f'{name}.log').write_text(r.stdout + r.stderr)
        print(name, r.stdout.strip(), flush=True)
        subprocess.run([S, 'stop'], check=True)
finally:
    subprocess.run([S, 'start'], env=base, check=True)
    print('RESTORED', json.loads(C.read_text()) == orig, flush=True)
