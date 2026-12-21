#!/usr/bin/env python3
"""Prefill and decode speed at chosen context sizes against a running Strata server.

    python3 tools/bench_tp2_context.py --url http://127.0.0.1:8095 --targets 85000 200000

The prompt is built to a token count measured with the model's own tokenizer
(the pack's tokenizer/ directory), sent as one /v1/chat/completions request, and
the server's own timings are read back: prompt_per_second is prefill,
predicted_per_second is decode.  One JSON file holds every measurement.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

FILLER = (
    "The river carried the morning light past the mill and into the valley, where the road "
    "turned north toward the old bridge. Every few hundred metres a marker stone recorded the "
    "distance, and the travellers counted them aloud as they walked. "
)


def load_tokenizer(folder: str):
    import strata_tokenizer as ST
    p = pathlib.Path(folder)
    vocab = json.loads((p / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (p / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((p / "token_type.json").read_text())
    tcfg = json.loads((p / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def build_text(tok, want_tokens: int, tag: str) -> tuple[str, int]:
    """Text whose own token count is within ~40 tokens of want_tokens."""
    sample = "".join(f"[{tag} {i:05d}] {FILLER}" for i in range(40))
    n0 = len(tok.encode(sample))
    ratio = len(sample) / n0                       # characters per token
    lines = max(1, int(want_tokens * ratio / len(sample)))
    text = "".join(f"[{tag} {i:05d}] {FILLER}" for i in range(lines))
    for _ in range(4):
        n = len(tok.encode(text))
        if abs(n - want_tokens) <= 40:
            return text, n
        lines = max(1, int(lines * want_tokens / max(n, 1)))
        text = "".join(f"[{tag} {i:05d}] {FILLER}" for i in range(lines))
    return text, len(tok.encode(text))


def post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_status(url: str) -> dict:
    with urllib.request.urlopen(url + "/v1/status", timeout=30) as r:
        return json.loads(r.read().decode())


def request_prompt(url: str, text: str, new_tokens: int, timeout: float, model: str = "ista-qwen3.8-flash-next-iq3_s") -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": text + "\n\nIgnore the text above. Count upward from 1, separated by spaces, and keep going until you are stopped."},
        ],
        "temperature": 0,
        "max_tokens": new_tokens,
        "stream": False,
    }
    t0 = time.time()
    reply = post(url, payload, timeout)
    wall = time.time() - t0
    timings = reply.get("timings") or (get_status(url).get("last_timings") or {})
    msg = ((reply.get("choices") or [{}])[0].get("message") or {})
    return {"wall_s": round(wall, 2), "usage": reply.get("usage") or {}, "timings": timings,
            "text_head": ((msg.get("content") or "") + (msg.get("reasoning_content") or ""))[:120].replace("\n", " ")}


def measure(url: str, tok, target: int, new_tokens: int, timeout: float, max_rounds: int = 4, nonce: str = "", model: str = "ista-qwen3.8-flash-next-iq3_s") -> dict:
    # The chat template (system message, suffixes, specials) adds a fixed number of tokens.
    # Measure it once; cache_n is counted too, so a reused prompt prefix cannot hide it.
    probe_text, probe_n = build_text(tok, 300, f"probe{target}{nonce}")
    probe = request_prompt(url, probe_text, 2, timeout, model)
    pt = probe.get("timings") or {}
    prompt_n = int(pt.get("prompt_n") or 0) + int(pt.get("cache_n") or 0)
    overhead = prompt_n - probe_n
    print(f"  chat-template overhead: {overhead} tokens", flush=True)

    overhead = max(overhead, 0)
    best = None
    for attempt in range(1, max_rounds + 1):
        # a different tag every round, so no prompt checkpoint from the previous round is reused
        text, own = build_text(tok, max(64, target - overhead), f"t{target // 1000}k-r{attempt}{nonce}")
        res = request_prompt(url, text, new_tokens, timeout, model)
        t = res.get("timings") or {}
        n = int(t.get("prompt_n") or 0) + int(t.get("cache_n") or 0)
        res["prompt_n"] = n
        res["attempt"] = attempt
        print(f"  round {attempt}: prompt_n={n} (target {target}, {100.0 * (n - target) / target:+.2f}%)", flush=True)
        best = res
        if abs(n - target) <= max(64, 0.002 * target):
            break
        overhead = max(0, overhead + (n - target))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--tokenizer", default="/media/linger/Local disk/models/RVN-Qwen3.8-Flash-Next-IQ3_S-Strata/pack/tokenizer")
    ap.add_argument("--targets", type=int, nargs="+", default=[85000, 200000])
    ap.add_argument("--max-tokens", type=int, default=128, help="new tokens per request (the decode window)")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--out", default="bench_tp2_context.json")
    ap.add_argument("--model", default="ista-qwen3.8-flash-next-iq3_s")
    ap.add_argument("--nonce", default=None, help="pin the prompt text (same nonce = same prompt in both arms)")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    nonce = a.nonce if a.nonce is not None else str(int(time.time()) % 100000)   # fresh prompt text unless pinned
    rows = []
    for target in a.targets:
        print(f"== {target} tokens", flush=True)
        try:
            res = measure(a.url, tok, target, a.max_tokens, a.timeout, nonce=nonce, model=a.model)
        except (urllib.error.URLError, OSError) as e:
            print(f"  request failed: {e}", file=sys.stderr)
            return 1
        t = res.get("timings") or {}
        row = {
            "target_tokens": target,
            "prompt_n": res["prompt_n"],
            "prefill_s": round((t.get("prompt_ms") or 0) / 1000.0, 2),
            "prefill_tok_s": t.get("prompt_per_second"),
            "decode_n": t.get("predicted_n"),
            "decode_s": round((t.get("predicted_ms") or 0) / 1000.0, 2),
            "decode_tok_s": t.get("predicted_per_second"),
            "wall_s": res["wall_s"],
            "text_head": res["text_head"],
            "raw_timings": t,
        }
        rows.append(row)
        print(f"  prefill {row['prefill_tok_s']} tok/s in {row['prefill_s']} s; "
              f"decode {row['decode_tok_s']} tok/s over {row['decode_s']} s", flush=True)

    with open(a.out, "w") as f:
        json.dump({"url": a.url, "max_tokens": a.max_tokens, "results": rows}, f, indent=2)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
