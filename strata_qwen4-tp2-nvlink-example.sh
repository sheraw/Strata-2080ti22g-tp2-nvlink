#!/usr/bin/env bash
# Strata TP2 NVLink P2P - Qwen4-35B-A3B (all 40 layers tensor-parallel across GPUs 0,1 over NVLink)
#
#   ./strata_qwen4-tp2-nvlink-example.sh [start|up|stop|status|log]
#
# Set the two paths below (or export REPO / BASE before running):
#   REPO  this Strata checkout (where build-split2-q4lite-p2p/ lives)
#   BASE  the directory holding split-native-*.gguf, tokenizer/, mtp-bf16/ and mmproj-F16.gguf
#
#   QUANT=iq4nl|iq3s   (default: iq4nl; iq4nl = 18% experts in RAM @ 1M ctx, iq3s = 0 experts in RAM)
#   VISION=1|0         (default: 1; CPU vision encoder by default so VRAM stays free for 1M KV + experts; VISION_GPU=1 uses GPU)
#   SPEC=2             (MTP draft depth, default 2)
#   MAX_CONTEXT=1048576
#
set -euo pipefail

REPO="${REPO:-/path/to/Strata}"
PY="${PY:-python3}"
ENGINE="${ENGINE:-$REPO/build-split2-q4lite-p2p/src/split/strata-split-2}"
BASE="${BASE:-/path/to/models/Qwen4-35B-A3B}"

QUANT="${QUANT:-iq4nl}"   # iq4nl | iq3s
case "$QUANT" in
  iq3s)
    NATIVE="${NATIVE:-$BASE/split-native-iq3s-q8ple.gguf}"
    TRUNK_GGUF="${TRUNK_GGUF:-$NATIVE}"
    MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-iq3s-tp2-nvlink}"
    DEF_EXPERT_RAM_GIB="0"
    DEF_TAG="iq3s-tp2-nvlink"
    ;;
  iq4nl)
    NATIVE="${NATIVE:-$BASE/split-native-iq4nl-q8ple.gguf}"
    TRUNK_GGUF="${TRUNK_GGUF:-$NATIVE}"
    MODEL_NAME="${MODEL_NAME:-qwen4-35b-a3b-iq4nl-tp2-nvlink}"
    DEF_EXPERT_RAM_GIB="3.0"
    DEF_TAG="iq4nl-tp2-nvlink"
    ;;
  *)
    echo "strata_qwen4-tp2-nvlink: QUANT must be iq3s or iq4nl (got: $QUANT)" >&2
    exit 1
    ;;
esac

TOKENIZER="${TOKENIZER:-$BASE/tokenizer}"
MTP_DIR="${MTP_DIR:-$BASE/mtp-bf16/rt-lr288-v2}"
EXPERT_PROFILE="${EXPERT_PROFILE:-$BASE/expert-profile-q4lite-uniform-raw.bin}"

TAG="${TAG:-$DEF_TAG}"
CONFIG="${CONFIG:-$REPO/strata-qwen4-$TAG.json}"
LOG="${LOG:-$REPO/strata-qwen4-$TAG.log}"
PIDFILE="${PIDFILE:-$REPO/.strata-qwen4-$TAG.pid}"

PORT="${PORT:-8095}"
GPUS="${GPUS:-0,1}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
SPEC="${SPEC:-2}"
LOOKUP="${LOOKUP:-15}"
CONV_CACHE_MIB="${CONV_CACHE_MIB:-4096}"
BATCH="${BATCH:-1}"

# NVLink P2P & Prefill 调优默认值
EXPERT_RAM_GIB="${EXPERT_RAM_GIB:-$DEF_EXPERT_RAM_GIB}"
PF_PASS="${PF_PASS:-4}"
PF_HCSPLIT_F16="${PF_HCSPLIT_F16:-1}"
PFX_ATTN_I8="${PFX_ATTN_I8:-1}"
SKIP_BAR1_CHECK="${SKIP_BAR1_CHECK:-1}"
MTP_EXPERTS="${MTP_EXPERTS:-q4_0}"

# Vision 开关（默认开启；默认走 CPU 编码器避免抢占 1M KV 显存，设 VISION_GPU=1 可切回 GPU）
VISION="${VISION:-1}"
VISION_EXE="${VISION_EXE:-$REPO/vision/strata-vision}"
VISION_MMPROJ="${VISION_MMPROJ:-$BASE/mmproj-F16.gguf}"
VISION_GPU="${VISION_GPU:-0}"
VISION_MAX_TOKENS="${VISION_MAX_TOKENS:-}"

die() { echo "strata_qwen4-tp2-nvlink: $*" >&2; exit 1; }
running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

check() {
    [ -x "$ENGINE" ] || die "P2P split engine missing: $ENGINE"
    [ -f "$NATIVE" ] || die "split-native GGUF missing: $NATIVE"
    [ -d "$MTP_DIR" ] || die "MTP dir missing: $MTP_DIR"
    [ -f "$EXPERT_PROFILE" ] || die "expert profile missing: $EXPERT_PROFILE"
    [ -d "$TOKENIZER" ] || die "tokenizer missing: $TOKENIZER"
    if [ "$VISION" != 0 ]; then
        [ -x "$VISION_EXE" ] || die "vision encoder missing: $VISION_EXE"
        [ -f "$VISION_MMPROJ" ] || die "mmproj missing: $VISION_MMPROJ"
        [ -f "$TRUNK_GGUF" ] || die "trunk GGUF missing (needed by vision): $TRUNK_GGUF"
    fi
}

write_config() {
    "$PY" - "$CONFIG" "$ENGINE" "$REPO" "$NATIVE" "$MTP_DIR" "$TOKENIZER" "$MODEL_NAME" "$LOG" "$PORT" "$GPUS" "$MAX_CONTEXT" "$SPEC" "$LOOKUP" "$CONV_CACHE_MIB" "$BATCH" "$EXPERT_PROFILE" "$EXPERT_RAM_GIB" "$PF_PASS" "$PF_HCSPLIT_F16" "$PFX_ATTN_I8" "$SKIP_BAR1_CHECK" "$MTP_EXPERTS" "$VISION" "$VISION_EXE" "$VISION_MMPROJ" "$TRUNK_GGUF" "$VISION_GPU" "$VISION_MAX_TOKENS" <<'PYEOF'
import json, os, sys
(out, engine, repo, native, mtp_dir, tok, model_name, log, port, gpus, ctx, spec, lookup, conv_mib, batch,
 profile, ram_gib, pf_pass, hcs_f16, attn_i8, skip_bar1, mtp_exp, vision_on, v_exe, v_mmproj, v_model, v_gpu, v_max) = sys.argv[1:]

args = [
    "--native", native,
    "--mtp", mtp_dir,
    "--max-context", ctx,
    "--spec", spec,
    "--lookup", lookup,
    "--conversation-cache-mib", conv_mib,
    "--batch", batch,
]
if vision_on not in ("", "0"):
    args.append("--vision")

env = {
    "FNX_SKIP_BAR1_CHECK": skip_bar1,
    "FNX_EXPERT_RAM_GIB": ram_gib,
    "FNX_PF_PASS": pf_pass,
    "FNX_PF_HCSPLIT_F16": hcs_f16,
    "FNX_PFX_ATTN_I8": attn_i8,
    "FNX_MTP_EXPERTS": mtp_exp,
    "FNX_EXPERT_PROFILE": profile,
    # 2026-12-15: keep these in the json too, so a manual start (not through the unit's Environment)
    # still gets the QSA-split fix and the display-card VRAM reserve (13:39 manual start lost both ->
    # reserve fell back to 512 and QSA split to 1 -> gdn_prompt illegal memory access at 14:04).
    "FNX_PF_QSA_SPLIT": os.environ.get("FNX_PF_QSA_SPLIT", "0"),
    "FNX_ARENA_RESERVE_MIB": os.environ.get("FNX_ARENA_RESERVE_MIB", "2048"),
    # 2026-12-22: HC calibration loose mode (LT=2) must reach the engine via the config env.
    "FNX_PF_HCSPLIT_LT": os.environ.get("FNX_PF_HCSPLIT_LT", "1"),
    # 2026-12-19: 共享专家并入 MoE launch（FNX_PF_EXTRA=2，已禁用）与 swiglu 合并（=1）；0 = 原路径。
    "FNX_PF_EXTRA": os.environ.get("FNX_PF_EXTRA", "0"),
}

# 2026-12-20: 路由延时测量开关透传（opt-in；未设置时与生产完全一致）。
# 注意 FNX_EAGER 在引擎侧是「非空即生效」（getenv() != nullptr），所以这里显式过滤空串和 0。
# 2026-12-23: FNX_PF_ROUTER_F16 加入透传（prefill router W_hi/W_lo 双 f16 GEMM，~1e-7 相对精度；
# 引擎默认 0=关；A/B 时在 unit env 设 1，接线本身不改变生产行为）
for _k in ("FNX_OP_TIME", "FNX_EAGER", "FNX_PF_TIMING", "FNX_PF_BREAKDOWN", "FNX_OP_TIME_W", "FNX_PF_ROUTER_F16", "FNX_PFX_GDN_TC"):
    _v = os.environ.get(_k)
    if _v not in (None, "", "0"):
        env[_k] = _v

# Turing fused prefill switches (2026-12-21): forward only when set in the unit env
for _k in ("STRATA_PF_FUSED", "STRATA_PF_FUSED_SM75", "STRATA_PF_FUSED_Q6K", "STRATA_PF_FUSED_SM75_KQ", "STRATA_PF_FUSED_KQ",
           "STRATA_PF_FUSED_Q6K", "STRATA_SM75_PERF", "STRATA_PF_FUSED_SM75_IQ", "STRATA_Q40_DOWN"):
    _v = os.environ.get(_k)
    if _v not in (None, ""):
        env[_k] = _v

cfg = {
    "exe": engine,
    "args": args,
    "env": env,
    "cwd": repo,
    "tokenizer": tok,
    "model_name": model_name,
    "log": log,
    "port": int(port),
    "gpu": [int(g) for g in gpus.split(",") if g.strip()],
    "gpus_asked": True,
    "drafting": "mtp",
    # 2026-12-17: 推理段整段重复（thinking 循环）的服务端防护。
    # - reasoning_loop_recovery: "recover" 检测到重复段落后切低 effort 继续，并抬高 presence penalty 打断循环；
    # - reasoning_budget_tokens: 思考上限（不设时按 max_tokens 自动算是 98304，太大），防止不受控的长思考。
    "reasoning_loop_recovery": os.environ.get("REASONING_LOOP_RECOVERY", "recover"),
    "reasoning_budget_tokens": int(os.environ.get("REASONING_BUDGET_TOKENS", "32768")),
}

if vision_on not in ("", "0"):
    v = {
        "exe": v_exe,
        "mmproj": v_mmproj,
        "model": v_model,
        "gpu": v_gpu not in ("", "0"),
    }
    if v_max:
        v["max_tokens"] = int(v_max)
    cfg["vision"] = v

with open(out, "w") as f:
    json.dump(cfg, f, indent=2)
print(out)
PYEOF
}

case "${1:-start}" in
start)
    check
    if running; then die "already running (pid $(cat "$PIDFILE")); use 'stop' first"; fi
    write_config >/dev/null
    : > "$LOG"
    cd "$REPO"
    nohup "$PY" terminal/serve/server.py \
        --engine strata \
        --config "$CONFIG" \
        --host 127.0.0.1 \
        --port "$PORT" \
        >> "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    echo "strata_qwen4-tp2-nvlink: starting ($QUANT, vision=$VISION) on GPUs $GPUS, ctx $MAX_CONTEXT..."
    echo "strata_qwen4-tp2-nvlink: log $LOG"
    for i in $(seq 1 120); do
        if ! running; then echo; die "server stopped; last lines of $LOG:"; tail -30 "$LOG" >&2; fi
        if curl -fsS -m 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
            echo "strata_qwen4-tp2-nvlink: ready at http://127.0.0.1:$PORT/v1  (pid $(cat "$PIDFILE"))"
            if [ "${WARMUP:-1}" != 0 ]; then
                "$PY" - "$PORT" "$MODEL_NAME" <<'PYWARM' >/dev/null 2>&1 || true
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {"model": model, "temperature": 0, "max_tokens": 16,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        "messages": [{"role": "user", "content": "Say ok."}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=120).read()
PYWARM
                echo "strata_qwen4-tp2-nvlink: warm-up done (WARMUP=0 skips)"
            fi
            exit 0
        fi
        sleep 2
    done
    die "not ready after 4 minutes; see $LOG"
    ;;
up)
    check
    if running; then die "already running (pid $(cat "$PIDFILE")); use 'stop' first"; fi
    write_config >/dev/null
    : > "$LOG"
    cd "$REPO"
    "$PY" terminal/serve/server.py \
        --engine strata \
        --config "$CONFIG" \
        --host 127.0.0.1 \
        --port "$PORT" \
        >> "$LOG" 2>&1 &
    echo $! > "$PIDFILE"
    trap 'echo; echo "strata_qwen4-tp2-nvlink: stopping ..."; "$0" stop >/dev/null 2>&1; exit 0' INT TERM
    echo "strata_qwen4-tp2-nvlink: starting ($QUANT, vision=$VISION) on GPUs $GPUS (Ctrl-C 停止)"
    tail -f "$LOG"
    ;;
stop)
    if running; then
        kill "$(cat "$PIDFILE")" 2>/dev/null || true
        for i in $(seq 1 30); do running || break; sleep 1; done
        running && kill -9 "$(cat "$PIDFILE")" 2>/dev/null || true
        echo "strata_qwen4-tp2-nvlink: stopped"
    else
        echo "strata_qwen4-tp2-nvlink: not running"
    fi
    rm -f "$PIDFILE"
    ;;
status)
    curl -fsS -m 10 "http://127.0.0.1:$PORT/health" 2>/dev/null || echo "strata_qwen4-tp2-nvlink: nothing answers on 127.0.0.1:$PORT"
    ;;
log)
    tail -f "$LOG"
    ;;
*)
    echo "usage: $0 [start|up|stop|status|log]" >&2
    exit 2
    ;;
esac
