#!/usr/bin/env python3
"""TP4 prefill/decode at 85K and 200K through the engine's stdin protocol (no HTTP)."""
import argparse, importlib.util, json, pathlib, re, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]

def load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / 'tools' / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

ap = argparse.ArgumentParser()
ap.add_argument('--targets', type=int, nargs='+', default=[85000, 200000])
ap.add_argument('--max-new', type=int, default=256)
ap.add_argument('--nonce', default='tp4ctx')
ap.add_argument('--out', default='diagnostics/compute/tp4-context.json')
ap.add_argument('--engine', default='strata-split-4')
ap.add_argument('--cards', default='0,1,2,3')
ap.add_argument('--expert-ram', default='off')
ap.add_argument('--main-engine', action='store_true', help='the normal two-card layer-split engine')
ap.add_argument('--model-dir', default='/media/linger/Local disk2/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S')
# the main engine's drafter, exactly as the production config carries it (the split branch keeps MTP)
ap.add_argument('--draft-model', default='/media/linger/plextor/Strata/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack')
ap.add_argument('--draft-conf', default='0.7')
ap.add_argument('--spec', default='4')
ap.add_argument('--ple-io', default='ram')
ap.add_argument('--env', action='append', default=None, help='KEY=VALUE for the engine; default: the production three')
ap.add_argument('--extra-args', default='')
ap.add_argument('--suffix', default='\n\nIgnore the text above. Count upward from 1, separated by spaces, and keep going until you are stopped.',
                help='the request line after the long text; the counting suffix drives draft acceptance up')
a = ap.parse_args()

bench = load('bench', 'bench_tp2_context.py')
tok = bench.load_tokenizer('/media/linger/Local disk2/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack/tokenizer')
ENGINE = (pathlib.Path(a.engine) if '/' in a.engine else ROOT / 'build-split4/src/split' / a.engine)
GGUF = '/media/linger/Local disk2/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf'
MTP = '/media/linger/Local disk2/models/mtp/rt'
VOCAB = '/media/linger/Local disk2/models/dflash2/draft_vocab.bin'

rows = []
for target in a.targets:
    text, _ = bench.build_text(tok, target, f'{a.nonce}{target}')
    ids = tok.encode(text + a.suffix, parse_special=True)
    env = {'PATH': '/usr/bin:/bin', 'HOME': str(pathlib.Path.home()),
           'CUDA_VISIBLE_DEVICES': a.cards, 'FNX_ARENA': '0', 'FNX_EXPERT_RAM_GIB': a.expert_ram}
    for kv in (a.env if a.env is not None else ['STRATA_P2P_HANDOFF=1', 'STRATA_EXPDEC=1', 'STRATA_SM75_EXPDEC_GU_TYPE=22']):
        k, _, v = kv.partition('=')
        env[k] = v
    if a.main_engine:
        md = a.model_dir
        args = [str(ENGINE), '--serve', '--pack', md + '/pack',
                '--native', md + '/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf',
                '--ple-gguf', md + '/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf',
                '--expert-profile', str(ROOT / 'data/expert-profile-ista-iq3_s.bin'),
                '--expert-cache', 'auto', '--prefill', 'auto', '--max-context', '262144', '--kv', 'int8',
                '--vram-reserve-mib', '700', '--draft', 'dflash2',
                '--draft-model', a.draft_model,
                '--draft-fallback', 'none', '--mtp-draft-vocab', VOCAB, '--spec', a.spec, '--draft-conf', a.draft_conf,
                '--ple-io', a.ple_io,
                '--layer-split', 'auto', '--conversation-cache-mib', '24320'] + a.extra_args.split()
    else:
        args = [str(ENGINE), '--serve', '--native', GGUF, '--mtp', MTP, '--draft-vocab', VOCAB,
                '--max-context', '262144', '--spec', '6', '--lookup', '15',
                '--conversation-cache-mib', '24320', '--batch', '1']
    t0 = time.time()
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    done = None
    sent = False
    try:
        for line in p.stdout:
            if line.startswith('READY') and not sent:
                p.stdin.write(f'GEN {a.max_new} temperature=0 ' + ','.join(map(str, ids)) + '\n')
                p.stdin.flush(); sent = True
            elif line.startswith('DONE'):
                done = line.strip(); p.stdin.write('QUIT\n'); p.stdin.flush(); break
            elif line.startswith('ERR'):
                print('engine error:', line.strip(), file=sys.stderr); break
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            p.terminate(); p.wait(timeout=60)
    load_s = time.time() - t0
    if not done:
        raise SystemExit(f'{target}: no DONE line')
    f = done.split()
    gen, prompt_n, prompt_ms, decode_ms = int(f[1]), int(f[2]), float(f[3]), float(f[4])
    row = {'target': target, 'prompt_n': prompt_n, 'prompt_ms': round(prompt_ms, 1),
           'prefill_tok_s': round(prompt_n / (prompt_ms / 1000.0), 1),
           'decode_n': gen, 'decode_ms': round(decode_ms, 1),
           'decode_tok_s': round(gen / (decode_ms / 1000.0), 1),
           'wall_s': round(load_s, 1)}
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
pathlib.Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2))
