#!/usr/bin/env bash
# Decode 自动化优化 · 单臂执行器
# 用法: run_arm.sh <REP> <ARM> ["ENV1=val ENV2=val"] [BIN_PATH]
# 每次调用: sleep 30 → 停服 → 设 200W/二进制/env → 8K+32K 256tok bench → trap 恢复生产(OPT3/200W)
# 结果: results/${REP}_${ARM}_8000.json 与 _32000.json
set -u
REP=${1:?rep required}; ARM=${2:?arm required}; EXTRA=${3:-}; BIN=${4:-}
REPO=/home/garcia/strata-build/hicaonmb-src
WS=/home/garcia/WorkBuddy/strata-test
OUT=$WS/decode-auto/results
UNIT=$HOME/.config/systemd/user/strata-tp2.service
BAK=$UNIT.bak-pre-decodeauto
CUR_ENGINE=$(grep "^Environment=ENGINE=" "$UNIT" | cut -d= -f3-)
PROD_BIN=/home/garcia/strata-build/strata-split-2.opt3-1226
ENGINE_LOG=$REPO/strata-qwen4-q6-tp2-nvlink.log
mkdir -p "$OUT"
LOG=$WS/decode-auto/logs/${REP}_${ARM}.log
mkdir -p "$(dirname "$LOG")"; : > "$LOG"; exec >>"$LOG" 2>&1
echo "=== ARM $REP/$ARM $(date '+%F %T') extra=[$EXTRA] bin=[${BIN:-production}]"

sleep 30
setsid nohup bash "$WS/tp2-telemetry.sh" >/dev/null 2>&1 &
sleep 2; TPID=$(cat "$WS/tp2-forensics/telemetry.pid" 2>/dev/null || echo "")
dep_stop() { systemctl --user stop strata-tp2.service 2>/dev/null
  for i in $(seq 1 90); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|awk '{s+=$1}END{print s}')
    [ "${u:-9999}" -lt 6000 ] && return 0; sleep 2; done; pkill -9 -f 'strata-split-2 --serve'; sleep 3; }
wait_loaded() { for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8096/v1/models 2>/dev/null|grep -q '"value": *"loaded"' && return 0; sleep 2; done; return 1; }
restore() {
  echo "--- cleanup $(date +%T)"
  [ -f "$BAK" ] && cp "$BAK" "$UNIT"
  systemctl --user daemon-reload; dep_stop; sudo -n nvidia-smi -pl 200 >/dev/null 2>&1
  cp -f "$PROD_BIN" "$CUR_ENGINE"
  echo "restored md5=$(md5sum "$CUR_ENGINE"|cut -c1-8)"
  for try in 1 2 3; do systemctl --user reset-failed strata-tp2.service 2>/dev/null; systemctl --user start strata-tp2.service 2>/dev/null
    if wait_loaded; then echo "production LOADED"; break; fi; done
  [ -n "$TPID" ] && kill "$TPID" 2>/dev/null
  echo "--- cleanup done $(date +%T)"
}
trap restore EXIT

[ -f "$BAK" ] || cp "$UNIT" "$BAK"
dep_stop
sudo -n nvidia-smi -pl 200 >/dev/null 2>&1
cp "$BAK" "$UNIT"
if [ -n "$BIN" ]; then
  cp -f "$BIN" "$CUR_ENGINE"
  echo "bin md5=$(md5sum "$CUR_ENGINE"|cut -c1-8)"
fi
for kv in $EXTRA; do sed -i "/^ExecStart=/i Environment=$kv" "$UNIT"; done
systemctl --user daemon-reload
for try in 1 2 3; do systemctl --user reset-failed strata-tp2.service 2>/dev/null; systemctl --user start strata-tp2.service 2>/dev/null
  wait_loaded && break; echo "retry $try"; done
grep -iE "precapture|onehop|error|failed" "$ENGINE_LOG" | tail -3
for tgt in 8000 32000; do
  ( cd "$REPO" && PYTHONPATH="$REPO/terminal/tools:$REPO/terminal:$REPO/terminal/serve" \
    python3 tools/bench_tp2_context.py --url http://127.0.0.1:8096 \
    --tokenizer /mnt/models/qwen4-tp2/tokenizer --targets "$tgt" --max-tokens 256 \
    --model qwen4-35b-a3b-q6-tp2-nvlink --nonce "DA_${REP}_${ARM}_${tgt}" \
    --out "$OUT/${REP}_${ARM}_${tgt}.json" ) 2>&1 | grep "decode" | tail -1
done
cp "$ENGINE_LOG" "$WS/decode-auto/logs/${REP}_${ARM}-engine.log"
echo "=== ARM DONE $(date +%T)"