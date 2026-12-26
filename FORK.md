# 本项目是什么

**Strata 的一个 fork 分支**，目标平台：**2 × RTX 2080 Ti 22 GB（sm_75，NVLink 桥）**，
在上面跑通**真张量并行（TP2）+ NVLink P2P**，并作为日常推理服务长期运行。

| 项 | 内容 |
|---|---|
| 上游 | `github.com/hicaonmb/Strata-2080ti22g-tp2`（源码快照；接手时该检出目录无 `.git`，commit 未知，以 `SRC/` 为准） |
| 更上游 | `github.com/johnfink8/sfnx`（split 引擎，MIT，John Fink）→ `github.com/Niko1221/Strata`（MIT，Niko1221 and the Strata contributors） |
| 上游引擎版本 | sfnx 0.1.70 lineage（`split/src/strata-split-2`） |
| 本 fork 搭建日期 | 2026-12-14 · **最后更新 2026-12-26**（含 12-15 QSA 竞态修复、12-16 PP 行与内核优化、12-17 Q6 原生特化、12-21~23 Q4_0 kernel 与 QSA union/shard 移植、12-23/24 Shale prefill 机制移植、12-26 Q6_K dequant 位一致优化与 decode graph 容量优化；200W 生产基线见 `BENCH.md` §10，prefill 机制见 §12） |
| 状态 | 生产可用（`strata start` 一键、开机自启、1M 上下文、视觉可用；**200W 功耗墙基线 12-23**：prefill 8K/32K/128K = 3,707/4,318/4,240 tok/s，decode ~205–216 tok/s，加载 26.6 s，`BENCH.md` §10；**12-24 Shale 机制后 prefill 8K 4,301 / 32K 5,172~5,480 tok/s**，decode 不变，§12） |

## 相对上游的改动（全部在本仓库内，可与上游重新合并）

| # | 改动 | 位置 |
|---|---|---|
| 1 | **转换脚本修 F32**（`ple_conv1d` / `ssm_alpha` / `ssm_beta` / `hc_*_inject` 必须是 F32，上游脚本漏了，导致加载 `is not F32` 直接失败） | `scripts/qwen4_split_native.py` |
| 2 | **systemd 服务**（`strata-tp2.service`：开机自启 + 退出码语义正确；12-15/16 更新：RESERVE=2048、CONV_CACHE_MIB=16384） | `deploy/` |
| 3 | **ctl 服务型档位**（`strata start` 直起 TP2，且 `do_stop` 同时查 cur/default） | `patches/strata-ctl-tp2service.patch` |
| 4 | **管理面板多引擎**（端口跟随 / fork `/metrics` 字段补齐 / `engine_kind` 与 `kind` 分离 / prefill 曲线三个 bug） | `patches/vllm-panel-multi-engine.patch`、`patches/panel-html-changes.txt` |
| 5 | **部署文档 + 性能基线 + 已知问题**（其他 AI 可直接套用） | `README.md`、`BENCH.md`、`notes/KNOWN-ISSUES.md` |
| 6 | ★ **QSA peer copy 竞态修复（12-15）**：`cells` 单缓冲被对端覆盖时，对端上一层 attention 还在读 ⇒ KV 越界、报错点随机漂移。修法 = 同一 `qsa_flag` 拆两拍（先等对端 attn(l-1) 用完 → 才 peer copy → 再等写完屏障）。修后 `QSA_SPLIT=1` 长 prefill 全过（250W：16K~128K = 3919~3994 tok/s，decode +5%） | `patches/prefill-qsa-peer-sync.patch`、`SRC/engine/src/split/src/prefill.cu` |
| 7 | ★ **补发上游 `PP` 行（12-16）**：fork 的 split 引擎不发 `PP <done> <total> <ms> <rate>`，server.py 解析的 `prefill_tok_s_mean` 恒 None ⇒ monitor 顶部 PREFILL 大字永远「—」。按 llama.cpp 格式在 `Engine::prefill()` chunk 循环里补发 | `patches/prefill-pp-line.patch` |
| 8 | ★ **split 内核位一致优化（12-16）**：QSA lookup 窗 multirow 打分（块只载一次，uint16 分数与 `k_idx_score` 位一致）、`kernels.cu` qsarows 分支、`dense.cuh` Q8S 线程/TC 模板参、`moe_q4k.cuh` 组内单趟加载（kernel-iter probe 实测各窗更快）、`moe.cuh` down 投影 warp-shuffle 归约（位一致）。全部默认路径，无新开关 | `patches/split-kernel-opt-20261216.patch` |
| 9 | **启动脚本加固（12-15）**：QSA/RESERVE 等关键 env 同时写进档位 json（手动 start 不再丢）；ready 探测 `/v1/status`→`/health`（API key 场景下不再 401 误杀） | `scripts/strata_qwen4-tp2-nvlink-example.sh` |
| 10 | ★ **Q6 原生特化 + 取证工具（12-17）**：① T_Q6_K 进白名单/三张 dispatch 表（gate/up 原生 Q6_K + down Q4_0 档，转换器 `qwen4_split_native.py --upcast q8_0`）；② prefill `MmTile<T_Q6_K>` tensor-core 核（`moe_mma.cuh`；210B/块非 16 倍数 ⇒ `mm_loadu4` 逐字节装 uint4，修 `cublas gemm: 13`）；③ Q6_K 专用 decode 核 `moe_q6k.cuh`（32 lanes/row、8×210B 块全 hoist 寄存器、算术序与 `vec_dot_q6_K_q8_1` 位一致；T=16 窗 -76%，T≥5 长窗显著）；④ qkv_segs：q/k/v 单次分段 Q8_0 launch 替代 3× `q8s_gemv`；⑤ `optime.hpp`（`FNX_OP_TIME` 每算子 CUDA-event 计时）+ `FNX_DECODE_STATS` 轮内分解；⑥ 150W 生产实测 decode 207~220 tok/s、prefill 128K 3547 tok/s（`BENCH.md` §9） | `patches/q6-native-20261217.patch`、`SRC/strata-qwen4-q6-tp2-nvlink.json` |
| 11 | ★ **Q4_0 kernel + QSA block-union/shard + router-f16（12-21~23）**：① Q4_0 down expert kernel `moe_q4_0.cuh` + `moe_fused_iq.cu` 的 Q4_0 fused-prefill 支持（`STRATA_Q40_DOWN` A/B 开关，12-21）；② prompt expert stage 按 arena 可借出槽位定尺寸（修 ~300k 后 prefill 尾部变慢）；③ Turing QSA 8-token block-union FP16 HMMA prompt attention（`attn_prompt_i8.cuh`/`qsa.cuh`/`kernels.*` union port + QSA shard ring：peer scores/flag 接线，12-22）；④ router-f16 port（W = W_hi + W_lo 补偿，`pf_common.cuh`/`prefill.cu` vec port）；⑤ HC s2 校准（`rprime` 接受 s2 gate，bench 门控位一致；松模式 `FNX_PF_HCSPLIT_LT=2` 经启动脚本透传）；⑥ `server.py` 修 sfnx BDONE 位置式 draft 计数（此前批量槽位恒报 draft_n=0）。档位 json 同步当前生产参数（q6：reserve 512、budget 16384、HCSPLIT_LT=2） | `patches/split-q40-qsaunion-20261223.patch`、`SRC/engine/src/split/src/moe_q4_0.cuh`、`SRC/terminal/serve/server.py`、`SRC/strata-qwen4-q6-tp2-nvlink.json` |

| 12 | ★ **Q6_K dequant 位一致指令级优化（12-26）**：`mm_loadu4` 改 `__funnelshift_r`（精确窗口 `w[i+s/4]`、移位 `(s*8)%32`；sm_75 PTX 70→20 条，20 万随机向量位等价 PASS）+ Q6_K `ds0/ds1/m0/m1` scale 从 `put()` 提到 `fetch()`。不动权重布局（与 decode 共享），200W 冷读交替 2 轮 md5 校验：8K 4801.3→4924.2 tok/s（**+2.56%**）、32K 5410.2→5517.7（**+1.99%**），配对 4/4 胜；`BENCH.md` §13 | `patches/prefill-q6k-funnel-20261226.patch` |

| 13 | ★ **decode 自动化优化：graph 预捕获 + 缓存容量（12-26）**：纠错双卡带宽模型（1232 GB/s 标称、实测仅用 23~52%，远未到带宽墙）；逐算子微基准否决 router f16split；`FNX_PRECAP=1` + `FNX_PRECAP_GRAPHS=512` 三轮交替 A/B，8K +2~8%、32K +9.85~13.90%，合计 decode +8~13%，零精度风险；`BENCH.md` §14、`deploy/strata-tp2.service` | `deploy/strata-tp2.service`（env 两行）、`decode-auto/`、`DECODE-AUTO-PLAN.md` |

补丁回放方法（对干净的 fork 检出）：

```bash
cd Strata-2080ti22g-tp2-main
patch -p1 < patches/prefill-qsa-peer-sync.patch      # 先
patch -p1 < patches/prefill-pp-line.patch            # 后（叠在 6 之上）
patch -p1 < patches/split-kernel-opt-20261216.patch  # 独立
patch -p1 < patches/q6-native-20261217.patch         # 叠在 8 之上（kernels.cu/dense.cuh 上下文重叠）
patch -p1 < patches/split-q40-qsaunion-20261223.patch  # 叠在 10 之上（kernels.cu/engine.cu/moe_mma 上下文重叠）
```

## 本 fork 不打算改的东西（明确边界）

- ~~不修上游 prefill 的 QSA 跨卡越界~~ → **12-15 已修**（改动 #6，两拍 flag 同步；原根治方案推演见 `notes/KNOWN-ISSUES.md` §1.5）。
  注意：修复在 250W 下净赚（`BENCH.md` §8.1）；150W 下"QSA_SPLIT=1 净负"是 12-15 q4kxl 引擎的旧结论，
  **12-17 引擎（qkv_segs 等）优化后 150W + QSA_SPLIT=1 已是生产基线**（decode 207~220 tok/s，`BENCH.md` §9）。
- 不改模型结构/量化方案（只用 Unsloth UD-IQ4_NL / UD-Q4_K_XL + 自转 PLE/MTP）
- `SRC/` 除上表 #6/#7/#8 列出的文件外保持与上游一致，便于 `git diff` 对齐上游更新

## 怎么用

```bash
less README.md            # 14 节部署手册，每步带判据
less BENCH.md             # 性能数字（§8 = 12-15/16 更新）
less notes/KNOWN-ISSUES.md  # bug 源码级细节（§1 已标修复状态）
less ACKNOWLEDGMENTS.md   # ★ 鸣谢：用到的开源项目与作者、许可证合规
```
