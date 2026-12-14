#!/usr/bin/env python3
"""Fixed 85K prompt: int8 vs k8v4 KV, two runs each, then restore the production int8 service."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "/home/linger/桌面/strata-tp2-rvn.sh"
CONFIG = ROOT / "strata-ista-iq3_s-tp2.json"
ENGINE = ROOT / "build-cuda13/strata"
BASE = "http://127.0.0.1:8095"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def status():
    with urllib.request.urlopen(BASE + "/v1/status", timeout=5) as r:
        return json.load(r)


def main():
    cfg = json.loads(CONFIG.read_text())
    assert cfg["gpu"] == [0, 1] and cfg["layer_split"] == "24"
    model_dir = "/media/linger/Local disk2/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S"
    bench = load("bench", "tools/bench_tp2_context.py")
    tok = bench.load_tokenizer(model_dir + "/pack/tokenizer")
    text, n = bench.build_text(tok, 85000, "kvprec85k")
    ids = tok.encode(text + "\n\nIgnore the text above. Count upward from 1, separated by spaces, and keep going until you are stopped.", parse_special=True)
    out = Path("/tmp") / f"kvprec-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"prompt {len(ids)} ids -> {out}", flush=True)
    (out / "prompt.txt").write_text(",".join(map(str, ids)))

    def engine_args(kv):
        a = []
        src = list(cfg["args"])
        i = src.index("--kv")
        src[i + 1] = kv
        a += src + list(cfg["user_args"])
        a += ["--layer-split", "24", "--conversation-cache-mib", "20224", "--serve"]
        return a

    env = {**os.environ, **cfg["env"], "CUDA_VISIBLE_DEVICES": "0,1",
           "STRATA_DECODE_TIMING": "1", "STRATA_ROUTE_TAIL_SKIP": "0"}
    env.pop("STRATA_STAGE_TIMING", None)
    restore = dict(os.environ, ENGINE=cfg["exe"], PLE_LOCK="0",
                   USER_ARGS=" ".join(cfg["user_args"]),
                   EXTRA_ENV=",".join(f"{k}={v}" for k, v in cfg["env"].items()))
    results = []
    if status()["activity"]["in_flight"]:
        raise RuntimeError("a request is in flight")
    subprocess.run([LAUNCHER, "stop"], check=True)
    try:
        for label, kv in (("int8-a", "int8"), ("k8v4-a", "k8v4"), ("k8v4-b", "k8v4"), ("int8-b", "int8")):
            log = out / f"{label}.log"
            stdin_lines = "".join(f"GEN {n_new} temperature=0 {','.join(map(str, ids))}\n" for n_new in (128, 256))
            (out / f"{label}.stdin").write_text(stdin_lines)
            t0 = time.time()
            with log.open("w") as fh:
                p = subprocess.run([str(ENGINE), *engine_args(kv)], cwd=ROOT, env=env,
                                   input=stdin_lines, text=True, stdout=fh, stderr=subprocess.STDOUT,
                                   timeout=3600)
            text_log = log.read_text(errors="replace")
            timings = re.findall(r"strata decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window", text_log)
            dones = re.findall(r"\[strata\] done: (\d+) tokens in \d+ s \(([\d.]+) tok/s\).*?expert cache ([\d.]+)% hit", text_log)
            row = {"arm": label, "kv": kv, "rc": p.returncode, "wall_s": round(time.time() - t0, 1),
                   "rounds": [{"windows": int(w), "avgT": float(t), "tok_per_win": float(k), "ms_per_win": float(ms)} for w, t, k, ms in timings],
                   "decode": [{"tokens": int(tk), "tok_s": float(ts), "cache_hit_pct": float(ch)} for tk, ts, ch in dones]}
            results.append(row)
            print(json.dumps(row), flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=2))
    finally:
        subprocess.run([LAUNCHER, "start"], env=restore, check=True)
        print("restored", status()["loaded"], json.loads(CONFIG.read_text())["args"][json.loads(CONFIG.read_text())["args"].index("--kv") + 1], flush=True)


if __name__ == "__main__":
    main()
