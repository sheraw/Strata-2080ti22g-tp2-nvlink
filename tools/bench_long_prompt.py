#!/usr/bin/env python3
"""Send one long prompt (token-exact) and print the server's own decode timings.

Fair-comparison helper for the #7224 fork: the author measured with a 32,768-token
prompt and 4,096 output tokens, where the prompt pass fills the expert caches
before decode starts. A 62-token prompt measures a cold cache instead.

    python3 tools/bench_long_prompt.py --prompt-tokens 32768 --max-tokens 4096 \
        --temperature 0.4 --out diagnostics/turing-fork-32k.json
"""
import argparse
import json
import pathlib
import time
import urllib.request

try:
    from tokenizers import Tokenizer
except Exception:            # optional: the fallback measures the ratio against the server
    Tokenizer = None

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOKENIZER = pathlib.Path("/media/linger/Local disk2/models/ISTA-Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S/pack/tokenizer/tokenizer.json")

SOURCE = (
    "广义相对论是爱因斯坦在1915年完成的引力理论。它把引力解释为时空的弯曲：物质和能量决定时空如何弯曲，"
    "而时空的弯曲又决定物体如何运动。这个理论预言了水星近日点进动、光线偏折、引力红移、引力透镜、"
    "引力波和黑洞等现象，其中大部分已经被观测证实。等效原理说，在局部自由下落的参考系里，引力与惯性力"
    "无法区分，因此引力不是一种力，而是时空几何的体现。场方程把里奇张量与能量动量张量联系起来，"
    "它的解在球对称真空情形下给出史瓦西度规，在旋转情形下给出克尔度规。宇宙学中，弗里德曼方程描述"
    "均匀各向同性宇宙的膨胀，暗能量与暴涨则是对观测的补充解释。数值相对论通过求解场方程模拟双黑洞并合，"
    "为引力波探测提供模板。量子引力尚未完成，弦论与圈量子引力是两条主要路线。"
)


def call(url: str, body: dict, timeout: int = 7200) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def probe_ratio(url: str, model: str, chars: int = 1000) -> tuple[str, float]:
    """chars per token, measured through the server's own tokenizer (a 1,000-character probe)."""
    text = (SOURCE * (chars // len(SOURCE) + 2))[:chars]
    d = call(url, {"model": model, "messages": [{"role": "user", "content": text}],
                   "temperature": 0.0, "max_tokens": 1, "stream": False}, timeout=600)
    n = (d.get("timings") or {}).get("prompt_n") or 0
    return text, (chars / n if n else 1.0)


def build_by_ratio(target: int, ratio: float) -> str:
    chars = int(target * ratio)
    return (SOURCE + "\n\n") * (chars // (len(SOURCE) + 2) + 1)


def build_prompt(tok, target: int) -> tuple[str, int]:
    text = ""
    n = 0
    while n < target:
        text += SOURCE + "\n\n"
        n = len(tok.encode(text, add_special_tokens=False).ids)
    # trim to the exact token count, then decode back
    ids = tok.encode(text, add_special_tokens=False).ids[:target]
    return tok.decode(ids), len(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-tokens", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--model", default="ista-qwen3.8-flash-next-iq3_s")
    ap.add_argument("--url", default="http://127.0.0.1:8095/v1/chat/completions")
    ap.add_argument("--out", default="diagnostics/turing-fork-32k.json")
    a = ap.parse_args()

    n = a.prompt_tokens
    try:
        if Tokenizer is None:
            raise RuntimeError("no tokenizers package")
        tok = Tokenizer.from_file(str(TOKENIZER))
        prompt, n = build_prompt(tok, a.prompt_tokens)
    except Exception as exc:                      # the pack's tokenizer.json is not a tokenizers file
        _, ratio = probe_ratio(a.url, a.model)
        prompt = build_by_ratio(a.prompt_tokens, ratio)
        print(f"tokenizer fallback ({exc}); {ratio:.3f} chars/token, prompt built for ~{a.prompt_tokens} tokens", flush=True)
    body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": a.temperature, "max_tokens": a.max_tokens, "stream": False}
    req = urllib.request.Request(a.url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as r:
        d = json.loads(r.read().decode())
    wall = time.perf_counter() - t0
    t = d.get("timings") or {}
    out = {
        "prompt_tokens": t.get("prompt_n", n),
        "completion_tokens": t.get("predicted_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prefill_tok_s": t.get("prompt_per_second"),
        "decode_ms": t.get("predicted_ms"),
        "decode_tok_s": t.get("predicted_per_second"),
        "ms_per_token": round(t["predicted_ms"] / t["predicted_n"], 3) if t.get("predicted_n") else None,
        "drafts_n": t.get("draft_n"),
        "drafts_accepted": t.get("draft_n_accepted"),
        "finish": (d.get("choices") or [{}])[0].get("finish_reason"),
        "wall_s": round(wall, 2),
    }
    pathlib.Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
