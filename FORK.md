# 本项目是什么

**Strata 的一个 fork 分支**，目标平台：**2 × RTX 2080 Ti 22 GB（sm_75，NVLink 桥）**，
在上面跑通**真张量并行（TP2）+ NVLink P2P**，并作为日常推理服务长期运行。

| 项 | 内容 |
|---|---|
| 上游 | `github.com/hicaonmb/Strata-2080ti22g-tp2`（源码快照；接手时该检出目录无 `.git`，commit 未知，以 `SRC/` 为准） |
| 上游引擎版本 | sfnx 0.1.70 lineage（`split/src/strata-split-2`） |
| 本 fork 搭建日期 | 2026-12-14 |
| 状态 | 生产可用（`strata start` 一键、开机自启、1M 上下文、视觉可用） |

## 相对上游的改动（全部在本仓库内，可与上游重新合并）

| # | 改动 | 位置 |
|---|---|---|
| 1 | **转换脚本修 F32**（`ple_conv1d` / `ssm_alpha` / `ssm_beta` / `hc_*_inject` 必须是 F32，上游脚本漏了，导致加载 `is not F32` 直接失败） | `scripts/qwen4_split_native.py` |
| 2 | **systemd 服务**（`strata-tp2.service`：开机自启 + 退出码语义正确） | `deploy/` |
| 3 | **ctl 服务型档位**（`strata start` 直起 TP2，且 `do_stop` 同时查 cur/default） | `patches/strata-ctl-tp2service.patch` |
| 4 | **管理面板多引擎**（端口跟随 / fork `/metrics` 字段补齐 / `engine_kind` 与 `kind` 分离 / prefill 曲线三个 bug） | `patches/vllm-panel-multi-engine.patch`、`patches/panel-html-changes.txt` |
| 5 | **部署文档 + 性能基线 + 已知问题**（其他 AI 可直接套用） | `README.md`、`BENCH.md`、`notes/KNOWN-ISSUES.md` |

## 本 fork 不打算改的东西（明确边界）

- 不修上游 prefill 的 QSA 跨卡越界（只提供 `FNX_PF_QSA_SPLIT=0` workaround；根治方案写在 `notes/KNOWN-ISSUES.md §1.5`）
- 不改模型结构/量化方案（只用 Unsloth UD-IQ4_NL + 自转 PLE/MTP）
- 不碰 `SRC/` 里的引擎源码（保持与上游一致，便于 `git diff` 对齐上游更新）

## 怎么用

```bash
# 复现整套部署
less README.md          # 14 节，每步带判据
# 看性能数字
less BENCH.md
# 排查故障
less notes/KNOWN-ISSUES.md
```
