#!/usr/bin/env python3
"""One fixed ~1K-token code task, measured per decode round.

    python3 tools/agent_round_bench.py --runs 3 --log <engine log>

The prompt is fixed (a small module with a real bug, its failing test and a short
caller).  Sampling is fixed: temperature 0, max_tokens 800, no thinking budget.
Every run sends the same prompt, so runs after the first reuse the conversation
checkpoint: what is measured is decode, not prefill.

Per run it records the engine's own numbers (prompt_n, cache_n, predicted_n,
prompt_ms, predicted_ms, drafts) plus whether the returned code passes the test.
After the runs it prints the last `strata decode timing` line broken out, which
is the per-round evidence: windows, ms/window, tokens/window and where the time
went (verify / GPU-reach wait / per-layer host / commit / draft).
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request

FILE = '''# inventory.py
from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    qty: int
    weight_g: int


def apply_batch(items, capacity):
    """Split items into batches of at most `capacity` items each."""
    batches = []
    current = []
    for item in items:
        current.append(item)
        if len(current) >= capacity:
            batches.append(current)
    if current:
        batches.append(current)
    return batches


def total_weight(batch):
    return sum(item.weight_g * item.qty for item in batch)
'''

TEST = '''# test_inventory.py
from inventory import Item, apply_batch, total_weight


def test_batches_exact():
    items = [Item("A", 1, 10), Item("B", 1, 20), Item("C", 1, 30), Item("D", 1, 40)]
    batches = apply_batch(items, 2)
    assert [[i.sku for i in b] for b in batches] == [["A", "B"], ["C", "D"]]


def test_total_weight():
    items = [Item("A", 2, 10), Item("B", 1, 20)]
    assert total_weight(items) == 40


def test_partial_last_batch():
    items = [Item("A", 1, 10), Item("B", 1, 20), Item("C", 1, 30)]
    assert [[i.sku for i in b] for b in apply_batch(items, 2)] == [["A", "B"], ["C"]]


def test_empty():
    assert apply_batch([], 2) == []


def test_capacity_one():
    items = [Item("A", 1, 10), Item("B", 1, 20)]
    assert [[i.sku for i in b] for b in apply_batch(items, 1)] == [["A"], ["B"]]
'''

CALLER = '''# report.py - the caller that noticed the bug
from inventory import Item, apply_batch, total_weight


def load(path):
    items = []
    with open(path) as fh:
        for line in fh:
            sku, qty, weight = line.strip().split(",")
            items.append(Item(sku, int(qty), int(weight)))
    return items


def manifest(items, capacity=2):
    rows = []
    for n, batch in enumerate(apply_batch(items, capacity), start=1):
        rows.append(f"batch {n}: " + ", ".join(f"{i.sku}x{i.qty}" for i in batch)
                    + f" ({total_weight(batch)} g)")
    return "\n".join(rows)


if __name__ == "__main__":
    import sys
    print(manifest(load(sys.argv[1])))
'''

LOG = '''$ python -m pytest test_inventory.py -x -q
F.
======================================================================
FAIL: test_batches_exact
----------------------------------------------------------------------
Traceback (most recent call last):
  File "test_inventory.py", line 8, in test_batches_exact
    assert [[i.sku for i in b] for b in batches] == [["A", "B"], ["C", "D"]]
AssertionError: assert [['A', 'B'], ['C', 'D'], ['C', 'D']] == [['A', 'B'], ['C', 'D']]
  Left contains one more item: ['C', 'D']
1 failed, 4 passed
======================================================================
short test summary info
FAILED test_inventory.py::test_batches_exact - AssertionError: assert [['A', 'B'], ['C', 'D'], ['C', 'D']] == [['A', 'B'], ['C', 'D']]
'''

PROMPT = f"""The code below has a bug. The failing test is shown after it.

```python
{FILE}```

```python
{TEST}```

```python
{CALLER}```

```text
{LOG}```

Find the bug, explain it in one sentence, then output the corrected version of
`apply_batch` alone in a single python code block. Do not change the signature or
the behaviour of `total_weight`.
"""


def post(url: str, prompt: str, timeout: float, model: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2500,
        "stream": False,
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def passes(text: str) -> tuple[bool, str]:
    """Run the returned apply_batch against the failing test's expectation."""
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = next((b for b in blocks if "def apply_batch" in b), "")
    if not code:
        start = text.rfind("def apply_batch")
        if start >= 0:
            code = text[start:]
    if not code.strip():
        return False, "no apply_batch code block"
    ns: dict = {}
    try:
        exec(code, {"__builtins__": __builtins__}, ns)   # noqa: S102 - a local test of generated code
    except Exception as e:                                # noqa: BLE001
        return False, f"does not exec: {e!r}"
    fn = ns.get("apply_batch")
    if not callable(fn):
        return False, "apply_batch missing"
    try:
        items = [("A", 1, 10), ("B", 1, 20), ("C", 1, 30), ("D", 1, 40)]
        got = fn([type("I", (), {"sku": s, "qty": q, "weight_g": w})() for s, q, w in items], 2)
        skus = [[getattr(i, "sku") for i in b] for b in got]
    except Exception as e:                                # noqa: BLE001
        return False, f"raised: {e!r}"
    return skus == [["A", "B"], ["C", "D"]], f"batches={skus}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--log", default="/media/linger/plextor/Strata/strata-ista-iq3_s-tp2.log")
    ap.add_argument("--model", default="ista-qwen3.8-flash-next-iq3_s")
    a = ap.parse_args()

    rows = []
    for i in range(a.runs):
        d = post(a.url, PROMPT, 900, a.model)
        u, t = d.get("usage") or {}, d.get("timings") or {}
        msg = ((d.get("choices") or [{}])[0].get("message") or {})
        text = (msg.get("content") or "")
        ok, why = passes(text)
        n, ms = int(t.get("predicted_n") or 0), float(t.get("predicted_ms") or 0)
        row = {
            "run": i + 1,
            "finish": (d.get("choices") or [{}])[0].get("finish_reason"),
            "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "predicted_n": n, "predicted_ms": round(ms, 1),
            "ms_per_token": round(ms / n, 3) if n else None,
            "tok_s": round(t.get("predicted_per_second") or 0, 1),
            "drafts": f"{t.get('draft_n_accepted', 0)}/{t.get('draft_n', 0)}",
            "usage_completion": u.get("completion_tokens"),
            "correct": ok, "check": why,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    print("\n--- last decode window breakdown from the log ---")
    try:
        lines = open(a.log, encoding="utf-8", errors="replace").read().splitlines()
        for pat in ("strata decode timing:", "strata decode GPU stages,"):
            for ln in reversed(lines):
                if pat in ln:
                    print(ln)
                    break
    except OSError as e:
        print(f"cannot read {a.log}: {e}")
    return 0 if all(r["correct"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
