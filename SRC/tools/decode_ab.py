#!/usr/bin/env python3
"""Decode speed, three times, on one cached prompt (for A/B comparisons of engine settings)."""
import json, sys, urllib.request

URL = "http://127.0.0.1:8095"
TEXT = ("The river carried the morning light past the mill and into the valley where the road turned north. " * 40) * 8


def post(body):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode())


base = {"model": "rvn-qwen3.8-flash-next-iq3_s", "temperature": 0,
        "messages": [{"role": "user", "content": TEXT + "\n\nNow count upward from 1 with spaces, keep going."}]}
post(dict(base, max_tokens=4))          # park the conversation so every run below is decode only

rows = []
for i in range(3):
    d = post(dict(base, max_tokens=256))
    t = d["timings"]
    rows.append((t["predicted_per_second"], t.get("draft_n_accepted", 0), t.get("draft_n", 0), t["prompt_n"], t.get("cache_n", 0)))
    print(f"run {i + 1}: decode {t['predicted_per_second']:.1f} tok/s, drafts {t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}, "
          f"prompt_n {t['prompt_n']} cache_n {t.get('cache_n', 0)}", flush=True)

speeds = sorted(r[0] for r in rows)
print(f"median decode: {speeds[len(speeds) // 2]:.1f} tok/s  (runs: {', '.join(f'{s:.1f}' for s in speeds)})")
