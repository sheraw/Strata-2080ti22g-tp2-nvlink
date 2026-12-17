# 本项目是什么

**Strata 的一个 fork 分支**，目标平台：**2 × RTX 2080 Ti 22 GB（sm_75，NVLink 桥）**，
在上面跑通**真张量并行（TP2）+ NVLink P2P**，并作为日常推理服务长期运行。

| 项 | 内容 |
|---|---|
| 上游 | `github.com/hicaonmb/Strata-2080ti22g-tp2`（源码快照；接手时该检出目录无 `.git`，commit 未知，以 `SRC/` 为准） |
| 更上游 | `github.com/johnfink8/sfnx`（split 引擎，MIT，John Fink）→ `github.com/Niko1221/Strata`（MIT，Niko1221 and the Strata contributors） |
| 上游引擎版本 | sfnx 0.1.70 lineage（`split/src/strata-split-2`） |
| 本 fork 搭建日期 | 2026-12-14 · **最后更新 2026-12-17**（含 12-15 QSA 竞态修复、12-16 PP 行与内核优化） |
| 状态 | 生产可用（`strata start` 一键、开机自启、1M 上下文、视觉可用） |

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

补丁回放方法（对干净的 fork 检出）：

```bash
cd Strata-2080ti22g-tp2-main
patch -p1 < patches/prefill-qsa-peer-sync.patch      # 先
patch -p1 < patches/prefill-pp-line.patch            # 后（叠在 6 之上）
patch -p1 < patches/split-kernel-opt-20261216.patch  # 独立
```

## 本 fork 不打算改的东西（明确边界）

- ~~不修上游 prefill 的 QSA 跨卡越界~~ → **12-15 已修**（改动 #6，两拍 flag 同步；原根治方案推演见 `notes/KNOWN-ISSUES.md` §1.5）。
  注意：修复只在 250W 下净赚；150W 功耗墙下 `QSA_SPLIT=1` 仍是负收益，生产保持 0（`BENCH.md` §8）。
- 不改模型结构/量化方案（只用 Unsloth UD-IQ4_NL / UD-Q4_K_XL + 自转 PLE/MTP）
- `SRC/` 除上表 #6/#7/#8 列出的文件外保持与上游一致，便于 `git diff` 对齐上游更新

## 怎么用

```bash
less README.md            # 14 节部署手册，每步带判据
less BENCH.md             # 性能数字（§8 = 12-15/16 更新）
less notes/KNOWN-ISSUES.md  # bug 源码级细节（§1 已标修复状态）
less ACKNOWLEDGMENTS.md   # ★ 鸣谢：用到的开源项目与作者、许可证合规
```