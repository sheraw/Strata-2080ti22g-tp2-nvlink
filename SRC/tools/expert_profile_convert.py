#!/usr/bin/env python3
"""Convert between the two expert-ranking files Strata uses.

Strata's own engine reads a "STRP" profile (`--expert-profile`, written by
`--expert-profile-save`):

    "STRP" | u32 x5 (version=1, n_layers, n_expert, slots, n_ranked)
           | n_ranked x (u16 layer, u16 expert)      # hottest first
           | n_layers*n_expert x i32                 # rank of each pair, -1 = unranked

The split engine (sFNX) reads raw tallies (`FNX_EXPERT_PROFILE`,
`engine/src/split/data/expert-routes.bin`):

    u32[2 * n_layers * n_expert]   # first half: decode counts, second: prompt counts

Both are the same n_layers x n_expert grid (Qwen3.8-Flash-Next: 48 x 512), so a
profile made on one side can be used on the other.

    python3 tools/expert_profile_convert.py --info  FILE
    python3 tools/expert_profile_convert.py FILE --out OUT.bin            # auto target
    python3 tools/expert_profile_convert.py FILE --to fnx --out OUT.bin
    python3 tools/expert_profile_convert.py FILE --to strata --out OUT.bin
    python3 tools/expert_profile_convert.py --selftest

Cross-layer note for strata -> fnx: sFNX divides each tally by the layer's expert
bytes, so equal tallies rank a small layer above a large one. Equal-byte layers
(Qwen3.8-Flash-Next) are exact; otherwise this converter cannot know the sizes and
keeps the original order within a layer.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

MAGIC = b"STRP"


def read_strata(path: Path):
    raw = path.read_bytes()
    if raw[:4] != MAGIC or len(raw) < 24:
        raise SystemExit(f"{path}: not a STRP profile")
    version, nl, ne, slots, n_ranked = struct.unpack_from("<5I", raw, 4)
    if version != 1:
        raise SystemExit(f"{path}: profile version {version}, this tool reads 1")
    want = 24 + n_ranked * 4 + nl * ne * 4
    if len(raw) < want:
        raise SystemExit(f"{path}: truncated ({len(raw)} < {want} bytes)")
    pairs = [struct.unpack_from("<HH", raw, 24 + i * 4) for i in range(n_ranked)]
    table = list(struct.unpack_from(f"<{nl * ne}i", raw, 24 + n_ranked * 4))
    return {"kind": "strata", "layers": nl, "experts": ne, "slots": slots,
            "ranked": pairs, "table": table, "bytes": len(raw)}


def read_fnx(path: Path, layers: int | None, experts: int | None):
    raw = path.read_bytes()
    n = len(raw) // 4
    if len(raw) % 4 or n % 2:
        raise SystemExit(f"{path}: {len(raw)} bytes is not 2 x u32 tallies")
    half = n // 2
    if layers and experts:
        if half != layers * experts:
            raise SystemExit(f"{path}: {half} tallies a half, not {layers}x{experts}")
    else:
        # infer: square-ish factorisation, 48 layers is the model's shape
        for nl in (48, 64, 32, 40, 56, 80, 96, 24, 12):
            if half % nl == 0:
                layers, experts = nl, half // nl
                break
        else:
            raise SystemExit(f"{path}: cannot infer the grid; pass --layers/--experts")
    vals = struct.unpack_from(f"<{n}I", raw, 0)
    return {"kind": "fnx", "layers": layers, "experts": experts,
            "decode": vals[:half], "prompt": vals[half:], "bytes": len(raw)}


def f(self):
    return self["kind"]


def emit_strata(ranked, layers, experts, out: Path):
    n = len(ranked)
    table = [-1] * (layers * experts)
    pair_bytes = bytearray()
    for r, (l, e) in enumerate(ranked):
        if not (0 <= l < layers and 0 <= e < experts):
            raise SystemExit(f"pair {r} = ({l}, {e}) is outside {layers}x{experts}")
        table[l * experts + e] = r
        pair_bytes += struct.pack("<HH", l, e)
    head = MAGIC + struct.pack("<5I", 1, layers, experts, n, n)
    body = struct.pack(f"<{layers * experts}i", *table)
    out.write_bytes(head + pair_bytes + body)
    return len(head) + len(pair_bytes) + len(body)


def emit_fnx(ranked, layers, experts, out: Path, weight: int = 1):
    """The fork scores an expert by (decode/total + prompt/total); give rank r the
    tally (n - r) so that hotter ranks score higher and the order survives."""
    size = layers * experts
    hot = [0] * size
    for r, (l, e) in enumerate(ranked):
        hot[l * experts + e] = (size - r) * weight
    out.write_bytes(struct.pack(f"<{2 * size}I", *(hot + hot)))
    return 8 * size


def f_from_strata(p, weight=1):
    return [tuple(x) for x in p["ranked"]]


def f_from_fnx(p):
    nl, ne = p["layers"], p["experts"]
    dec, prm = p["decode"], p["prompt"]
    td = max(1, sum(dec))
    tp = max(1, sum(prm))
    score = [dec[i] / td + prm[i] / tp for i in range(nl * ne)]
    order = sorted(range(nl * ne), key=lambda i: (-score[i], i))
    return [(i // ne, i % ne) for i in order]


def selftest():
    import tempfile
    nl, ne = 48, 512
    first = [(l, e) for l in range(nl) for e in range(ne)]
    first = first[7:] + first[:7]                    # a non-trivial order
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        strata_a = d / "a.bin"
        emit_strata(first, nl, ne, strata_a)

        p = read_strata(strata_a)
        assert p["layers"] == nl and p["experts"] == ne and p["ranked"] == first, "strata round trip"

        fnx_b = d / "b.bin"
        assert emit_fnx(f_from_strata(p), nl, ne, fnx_b) == 8 * nl * ne
        q = read_fnx(fnx_b, nl, ne)
        assert q["layers"] == nl and f_from_fnx(q) == first, "strata -> fnx keeps the order"

        back = d / "c.bin"
        emit_strata(f_from_fnx(q), nl, ne, back)
        r = read_strata(back)
        assert r["ranked"] == first, "fnx -> strata keeps the order"
        want = [0] * (nl * ne)
        for rank, (l, e) in enumerate(first):
            want[l * ne + e] = rank
        assert r["table"] == want, "table is the rank of each pair"
        print("selftest: ok (strata -> fnx -> strata keeps 24576 pairs, header and table)")
        print(f"  strata {p['bytes']} bytes, fnx {q['bytes']} bytes")


def summarize(p):
    if p["kind"] == "strata":
        print(f"format   STRP v1  {p['layers']} layers x {p['experts']} experts  slots {p['slots']}")
        print(f"ranked   {len(p['ranked'])} pairs (first: {p['ranked'][:3]})")
        unranked = sum(1 for v in p["table"] if v < 0)
        print(f"table    {len(p['table'])} entries, {unranked} unranked")
    else:
        dec, prm = p["decode"], p["prompt"]
        print(f"format   sFNX tallies  {p['layers']} layers x {p['experts']} experts")
        print(f"decode   total {sum(dec)}, nonzero {sum(1 for v in dec if v)}")
        print(f"prompt   total {sum(prm)}, nonzero {sum(1 for v in prm if v)}")
        top = sorted(range(len(dec)), key=lambda i: -(dec[i] + prm[i]))[:3]
        ne = p["experts"]
        print(f"hottest  {[(i // ne, i % ne) for i in top]}")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--to", choices=("fnx", "strata"))
    ap.add_argument("--layers", type=int)
    ap.add_argument("--experts", type=int)
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)

    if a.selftest:
        selftest()
        return 0
    if not a.file:
        ap.error("a profile file is required (or --selftest)")

    raw_head = a.file.read_bytes()[:4]
    if raw_head == MAGIC:
        p = read_strata(a.file)
    else:
        p = read_fnx(a.file, a.layers, a.experts)

    if a.info or not a.out:
        print(f"{a.file}: {p['bytes']} bytes")
        summarize(p)
        if not a.out:
            return 0

    target = a.to or ("fnx" if p["kind"] == "strata" else "strata")
    if target == "fnx":
        n = emit_fnx(f_from_strata(p) if p["kind"] == "strata" else f_from_fnx(p), p["layers"], p["experts"], a.out)
    else:
        n = emit_strata(f_from_strata(p) if p["kind"] == "strata" else f_from_fnx(p), p["layers"], p["experts"], a.out)
    print(f"wrote {a.out} ({target} format, {n} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
