# 性能基线（2026-12-14 实测）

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
