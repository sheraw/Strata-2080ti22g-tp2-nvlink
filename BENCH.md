# 性能基线（2026-12-14 实测；§8 = 12-15/12-16 更新）

环境：2 × RTX 2080 Ti 22 GB（NVLink NV1），2 × E5-2696 v3，125.7 GB RAM，内核 6.18.48，CUDA 12.9。
引擎：`hicaonmb-src/build-hicaonmb-split2/src/split/strata-split-2`（85,817,320 B）。
模型：`split-native-iq4nl-q8ple.gguf`（40 GB = IQ4_NL 主干 21.58 GB + Q8_0 PLE 20.27 GiB）。

---

## 1. 三档对照（同模型同硬件，只改开关）

| 配置 | decode | prefill 32K | prefill 128K | prefill 上限 | 说明 |
|---|---|---|---|---|---|
| **`FNX_PF_QSA_SPLIT=0`**（生产） | 140 → **152**¹ | **3574~3615** | **3507** | **130K ✓** | QSA 只在一卡算 |
| `FNX_PF_QSA_SPLIT=1`（引擎默认） | **151** | 崩 | 崩 | **11.6K** | 第二块满 8192 行越界 |
| `QSA_SPLIT=1` + `PF_STEP_SYNC=1` | 138 | 2685 | 未测 | 32K ✓ | 每步同步，慢 26% |
| 单卡 Q6（旧生产，8090） | 103~106 | ~3200 | — | 长 prompt 可用 | 对照基线 |

¹ 152 是无显存预留（`ARENA_RESERVE_MIB=512`）时的值；**生产取 `RESERVE=1536` 给桌面留 1.3 GiB，实测 decode 120**。
   两种都远高于单卡 103~106。

---

## 2. prefill 曲线（`QSA_SPLIT=0`，`RESERVE=512` 那轮）

| prompt | 耗时 | 速率 |
|---|---|---|
| 11,664 tok | 3,078 ms | **3,789 tok/s** |
| 16,253 tok | 4,658 ms | 3,489 tok/s |
| 32,455 tok | 9,023 ms | 3,597 tok/s |
| 65,078 tok | 18,192 ms | 3,577 tok/s |
| **130,037 tok** | 37,077 ms | **3,507 tok/s** |

留显存后（`RESERVE=1536`）：32,427 tok / 10,078 ms = **3,218 tok/s**。

---

## 3. decode 明细（引擎自报，最准）

```
grep -a "generated in" strata-qwen4-iq4nl-tp2-nvlink.log | tail
```

| 场景 | 输出 | 耗时 | 速率 | 接受率 |
|---|---|---|---|---|
| RESERVE=512 | 1,229 tok | 8,466 ms | **150.9 tok/s** | 626/1317 = 47.5% |
| RESERVE=512 | 1,227 tok | 8,332 ms | **153.3 tok/s** | 47.5% |
| RESERVE=1536 | 900 tok | 7,532 ms | **119.5 tok/s** | 458/885 = 51.8% |
| EXPERT_RAM_GIB=6.0 | 900 tok | 9,128 ms | 98.6 tok/s | 51.8% ❌ |

**接受率是 decode 的天花板**：TP2 跨卡求和用 fp16，draft 与 verify 数值不一致 ⇒ 47~52%（单卡 Q6 是 76~79%）。
若能把接受率提到 78% 且每轮耗时不变，decode 会到 ~180。`FNX_RING_F32=1` 能提到 50% 但每轮 13.4→17.7 ms，净负。

---

## 4. 加载与显存

| 项 | 值 |
|---|---|
| 冷加载（页缓存冷） | 79.0 s |
| 常加载 | 27.0~31.4 s（原单卡 Q6：180~201 s） |
| 权重读取 | `weights read in 9.3 s (12.4 GB disk + 9.4 GB page cache), placed in 29.0 s` |
| 显存 | GPU0 19,585 / GPU1 20,709 MiB（卡 22,528） |
| 每卡 arena 后余量 | card0 2,462 MiB / card1 1,535 MiB |
| KV pool | int8，positions 1,087,680（1M ctx 需 1,048,576） |

---

## 5. prefill 时间构成（为什么别人 5537 我们 3574）

引擎自带计时（`FNX_PF_TIMING=1`）：

```
prefill pass at 0: 1 chunks, 1100 rows in 928.0 ms
  (embed + upload 2.5 ms, enqueued in 775.0 ms, draft layer 0.0 ms)
```

**775 ms / 928 ms = 83% 是 CPU 单线程 enqueue**。GPU 计算只占小头。
⇒ 本机 prefill 的上限被 CPU 入队卡住，不是带宽/算力；报告里的 5537 是更快单核 + QSA split 全开 + 热态口径。

---

## 6. 稳定性

| 测试 | 结果 |
|---|---|
| soak 20 请求（96 tok/请求） | **20/20 成功，0 失败，28 s** |
| 长时间连续（19:00~23:40） | 无锁死、无 Xid |
| 32K prefill × 3 连发（QSA_SPLIT=0） | 全部成功 |

---

## 7. 历史对照（TP2 从 0 到可用）

| 阶段 | decode | prefill | 备注 |
|---|---|---|---|
| 12-11 旧 split 引擎 | 134~141 | — | 8.24→7.08 ms/round，14 次锁死 |
| 12-14 Q4_K_XL + fork | 139.8 | 3105~3166 | 首次不锁死 |
| 12-14 IQ4_NL + fork | 149.5~153.3 | 3489~3790 | 量化换小 +9.5% |
| **12-14 生产（QSA_SPLIT=0 + RESERVE=1536）** | **120** | **3236** | 给桌面让 1.3 GiB |

---

## 8. 12-15 / 12-16 更新（QSA 竞态修复 · 功耗墙 · 内核优化）

### 8.1 QSA peer copy 竞态修复验证（12-15，250W，`QSA_SPLIT=1`）

修复 = `prefill.cu` 同一 `qsa_flag` 拆两拍（先等对端 attn(l-1) 用完 cells → 才 peer copy → 再等写完屏障），
见 `patches/prefill-qsa-peer-sync.patch`。**修前该配置 >12K prompt 必崩**（越界 + 竞态）。

验证（qsa-fix-verify.py，250W）：

| prompt | 结果 |
|---|---|
| 16K | OK 16243 tok / 4.1 s = **3919 tok/s** |
| 32K | OK 32575 / 8.2 s = **3983 tok/s** |
| 64K | OK 64709 / 16.2 s = **3994 tok/s** |
| 128K | OK 130023 / 33.1 s = **3923 tok/s** |
| decode 900 tok | **150.4 tok/s**（drafts 458/885，442 rounds） |

同口径 bench（tp2_bench.py，250W，QSA_SPLIT 0 vs 1）：

| 项 | QSA=0 基线 | QSA=1 修复后 | 变化 |
|---|---|---|---|
| prefill 2K | 2658 | 2537 | −4.5%（小 chunk 两拍 sync 开销/噪声） |
| prefill 8K | 3386 | 3681 | **+8.7%** |
| prefill 32K | 3789 | 3929 | **+3.7%** |
| prefill 128K | 3507 | 3923 | **+11.9%** |
| decode 2K/8K/32K | 189.8/200.2/200.7 | 199.1/210.2/210.6 | **+5%** |

### 8.2 功耗墙 150W vs 250W（12-15，QSA_SPLIT=0 口径）

| 项 | 150W | 250W | 增益 |
|---|---|---|---|
| prefill 2K | 2188 | 2658 | +21% |
| prefill 8K | 2796 | 3386 | +21% |
| prefill 32K | 3051 | 3789 | +24% |
| decode 2K | 179.4 | 189.8 | +6% |
| decode 8K | 183.2 | 200.2 | +9% |
| decode 32K | 184.5 | 200.7 | +9% |

**生产机保持 150W（用户设定）**；§8.1 的 3919~3994 / ~210 都是 **250W** 下的数，别混用。
（重启后驱动会复位功耗墙；由系统级 gpu-power-limit 服务管理，unit 里不再重复设置。）

### 8.3 150W 下 `QSA_SPLIT=1` 是净负（12-15）

两卡 split QSA 短时功耗高、150W 下更早撞 SW Power Cap：

| 150W | prefill 2K | prefill 8K | decode 2K | decode 8K |
|---|---|---|---|---|
| `QSA_SPLIT=1` | 1073 | 2022 | 162.7 | 161.8 |
| **`QSA_SPLIT=0`** | **1990** | **2701** | 165.2 | **180.1** |

⇒ **150W 生产保持 `QSA_SPLIT=0`**；#6 的修复保留在源码里（250W 时有正收益）。

### 8.4 12-16 内核优化（位一致，`patches/split-kernel-opt-20261216.patch`）

| 文件 | 改动 | 依据（源码内记录） |
|---|---|---|
| `qsa.cuh` + `kernels.cu` | lookup 窗（T>4）multirow 打分：每线程把 pooled 块只载一次、给整窗所有行打分 | uint16 分数与 `k_idx_score` 逐位一致（fmaf 序相同） |
| `moe_q4k.cuh` | lane 的 Q4K_GPL 组单趟全载再点积 | kernel-iter probe t256_s1 arm（12-16）：位一致且 2×2080 Ti 实测各窗更快 |
| `moe.cuh` | down 投影的 nb 单元结果用 warp shuffle 归约（u==0 同 k 序、从 0.f 起加） | 与 shared part 循环位一致；需 32%nb==0，其余宽度保留 k_moe_down |
| `dense.cuh` | Q8S 模板加 THREADS/TC 参 | 重构，行为不变 |

⚠ 这几项**本包未附独立 A/B 数字**（改动时未跑 tp2_bench 全流程）；正确性依据是上表的位一致论证。
接手若要复核：同 prompt 同 temperature 对拍输出 token 序列，再按 §2 口径测速。

### 8.5 12-16 服务面修复

- **PP 行**（`patches/prefill-pp-line.patch`）：引擎按上游 llama.cpp 格式发 `PP <done> <total> <ms> <rate>`，
  server.py 原生解析 ⇒ monitor 顶部 PREFILL 大字恢复（实测 87K prompt：3054→3026→2980 tok/s 随 chunk 更新）。
- **会话缓存 4→16 GiB**（unit `CONV_CACHE_MIB=16384`）：多会话切换从"全量重读 88 s"变为 **0.2~0.4 s 命中**。
- **arena 预留 1536→2048 MiB**：GPU1 桌面/EDA 起来后不再只剩 195 MiB。
