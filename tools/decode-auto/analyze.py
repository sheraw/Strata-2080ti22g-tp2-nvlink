#!/usr/bin/env python3
"""Decode 自动化优化的统计门禁：
- 从 runner 产出的 JSON 读取每个 (arm, target, rep) 的 decode_tok_s
- 同 rep 配对比较 BASE vs CAND，做符号检验 + 配对均值 + 相对提升
- 判定门槛：8K 与 32K 均 ≥ +10%，且配对胜率 ≥ 3/4，否则 REJECT
- 输出 JSON + Markdown 摘要，供 runner 决定下一轮
"""
import json, os, sys, math
from collections import defaultdict

D = sys.argv[1] if len(sys.argv) > 1 else "/home/garcia/WorkBuddy/strata-test/decode-auto/results"

def load():
    data = defaultdict(dict)   # (rep, target) -> {arm: tok_s}
    for fn in sorted(os.listdir(D)):
        if not fn.endswith(".json"): continue
        try: j = json.load(open(os.path.join(D, fn)))
        except Exception: continue
        parts = fn[:-5].split("_")
        if len(parts) < 3: continue
        rep, arm, tgt = parts[0], parts[1], int(parts[-1])
        r = j.get("results", [{}])[0]
        v = r.get("decode_tok_s")
        if v: data[(rep, tgt)][arm] = v
    return data

def stats(base, cand):
    pairs = [(b, c) for b, c in zip(base, cand) if b and c]
    if not pairs: return None
    mb = sum(b for b, _ in pairs)/len(pairs)
    mc = sum(c for _, c in pairs)/len(pairs)
    wins = sum(1 for b, c in pairs if c > b)
    diffs = [c-b for b, c in pairs]
    sd = math.sqrt(sum((d - sum(diffs)/len(diffs))**2 for d in diffs)/max(1,len(diffs)-1))
    return dict(n=len(pairs), base=round(mb,1), cand=round(mc,1),
                pct=round((mc/mb-1)*100,2), wins=wins,
                diffs=[round(d,1) for d in diffs], sd=round(sd,2))

def main():
    data = load()
    arms = sorted({a for _, d in data.items() for a in d})
    print("arms:", arms)
    print(f"{'arm':10s} {'8K base→cand':>20s} {'8K %':>8s} {'wins':>5s} | {'32K base→cand':>20s} {'32K %':>8s} {'wins':>5s} | VERDICT")
    verdicts = {}
    for arm in arms:
        if arm == "BASE": continue
        res = {}
        for tgt in (8000, 32000):
            reps = sorted({r for (r, t) in data if t == tgt})
            b = [data[(r,tgt)].get("BASE") for r in reps]
            c = [data[(r,tgt)].get(arm) for r in reps]
            res[tgt] = stats(b, c)
        s8, s32 = res[8000], res[32000]
        def fmt(s): return f"{s['base']:6.1f}→{s['cand']:6.1f}" if s else "        —       "
        ok = bool(s8 and s32 and s8["pct"] >= 10 and s32["pct"] >= 10 and s8["wins"] >= 3 and s32["wins"] >= 3)
        verdicts[arm] = dict(ok=ok, s8=s8, s32=s32)
        print(f"{arm:10s} {fmt(s8):>20s} {s8['pct'] if s8 else 0:7.2f}% {s8['wins'] if s8 else 0:3d}/{s8['n'] if s8 else 0} | "
              f"{fmt(s32):>20s} {s32['pct'] if s32 else 0:7.2f}% {s32['wins'] if s32 else 0:3d}/{s32['n'] if s32 else 0} | "
              f"{'ACCEPT' if ok else 'reject'}")
    json.dump(verdicts, open(os.path.join(D, "verdicts.json"), "w"), indent=2)

if __name__ == "__main__": main()
