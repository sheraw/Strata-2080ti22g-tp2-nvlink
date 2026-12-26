# 性能基线（2026-12-14 实测；§8 = 12-15/12-16 更新；§9 = 12-17 Q6 原生生产基线；§10 = 12-23 200W 功耗墙基线；§11 = 12-23 spec4/路由器探针负结论）

环境：2 × RTX 2080 Ti 22 GB（NVLink NV1），2 × E5-2696 v3，125.7 GB RAM，内核 6.18.48，CUDA 12.9。
引擎：`hicaonmb-src/build-hicaonmb-split2/src/split/strata-split-2`（85,817,320 B）。
模型：`split-native-iq4nl-q8ple.gguf`（40 GB = IQ4_NL 主干 21.58 GB + Q8_0 PLE 20.27 GiB）。

> ⚠ §1~§8 是 iq4nl/q4kxl 时代的历史基线；§9 是 150W 口径；**当前生产基线 = §10（2026-12-23 q6natd 档，200W 功耗墙）**。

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

---

## 9. 2026-12-17 Q6 原生生产基线（当前生产档重测）

生产档更换：`split-native-q6natd-q8ple.gguf`（44.2 GiB = gate/up 原生 Q6_K + down Q4_0 + Q8 PLE；
转换器 `qwen4_split_native.py` 新增 `--upcast q8_0`）。引擎 = 12-17 20:13 构建（96,567,296 B），
含 Q6 原生特化 + Q6_K 专用 decode kernel（`moe_q6k.cuh`）+ prefill `MmTile<T_Q6_K>` + qkv_segs 单次分段
Q8_0 launch + `FNX_OP_TIME`/`FNX_DECODE_STATS` 取证工具（回放：`patches/q6-native-20261217.patch`）。
配置 `strata-qwen4-q6-tp2-nvlink.json`：spec2 / lookup15 / batch2 / `FNX_PF_QSA_SPLIT=1` /
`ARENA_RESERVE_MIB=2048` / conv-cache 16 GiB / `EXPERT_RAM_GIB=0` / MTP draft 专家 q4_0。
**功耗墙 150W（生产设定，未解锁）。**

### 9.1 加载与显存（22:03 实启）

| 项 | 值 |
|---|---|
| 加载 | **39.6 s**（24.6 GB 磁盘读 @1.11 GB/s + 0.5 GB 页缓存；原单卡 Q6：180~201 s） |
| arena 后显存余量 | card0 2,956 / card1 1,822 MiB |
| KV pool | int8，1,220,544 positions（1M ctx 需 1,048,576） |
| 运行时显存占用 | 19,050 / 20,179 MiB（带真实 agent 会话并发） |

### 9.2 tp2_bench 重测（22:47 · 冷 prompt+nonce · count-up 任务 · 服务器自报 + sfnx 行）

污染检查：套件窗口内新增 sfnx 行 = **7/7**（全部为本 bench 请求，零并发干扰）。

| prompt | prefill | decode（128 tok） |
|---|---|---|
| 2K | 695 tok/s¹ | 219.6 tok/s |
| 8K | 3,167 tok/s | 209.2 tok/s |
| 32K | **3,171~3,517 tok/s**（4 跑） | 215.6 tok/s |
| 128K | **3,547 tok/s** | 210.0 tok/s |

¹ 2K 为引擎长时间空闲后的首个请求（时钟爬升/冷路径），属离群值；口径以 8K 及以上为准。

decode 长文（32K prompt、900 tok 目标）：**207.4~209.3 tok/s**（13.9~14.3 ms/轮；900 tok / 303 轮）。
**接受率口径警示**：count-up 任务高度可预测，本 bench 接受率 97~98%（597/610）；
真实文本接受率仍是 §3 的 47~52%，真实文本 decode 会低于本表——但与 §8 各表口径完全相同
（同 count-up 任务），跨期对比有效。

### 9.3 同晚真实 agent 会话（非 bench，真实流量，缓存对话）

| 时点 | 上下文 | 单轮输出 | 速率 |
|---|---|---|---|
| 晚 | 16.1K（冷） | 308 tok | 182.4 tok/s |
| 晚 | 47.7K（95% 命中） | 2,105 tok | 170.9 tok/s |
| 深夜 | 146.6K | 2,571 tok | 146.0 tok/s |
| 深夜 | **153.2K**（98.8% 命中） | **9,351 tok**（60 s 连续） | **155.7 tok/s** |

多轮长上下文缓存对话稳定运行，无锁死、无 Xid。

### 9.4 与历史口径对照

| 口径 | decode | prefill 32K / 128K | 加载 | 功耗 |
|---|---|---|---|---|
| 12-15 q4kxl·250W·QSA1（§8.1） | ~210 | 3,929 / 3,923 | 27~32 s | 250W 解锁 |
| 12-15 q4kxl·150W（§8.2/8.3） | 160~180 | 3,051 / — | — | 150W |
| **12-17 q6natd·150W（本节）** | **207~220** | **3,171~3,517 / 3,547** | **39.6 s** | **150W 生产** |

decode 与旧 250W 口径持平略好（无需解锁功耗墙）；prefill 比 q4kxl@250W 低 ~10%（Q6 专家字节更多）；
加载比旧 27~32 s 慢（44.2 GiB 对 40 GiB，且本轮大头是冷磁盘读）。

⚠ §8.3「150W 下 QSA_SPLIT=1 净负」的结论基于 12-15 的 q4kxl 引擎；12-17 引擎（qkv_segs 等）之后，
**QSA_SPLIT=1 @150W 即当前生产基线**（本节数字都在该配置下测得）。如需复核对比，用 tp2_bench.py 重测。

---

## 10. 2026-12-23 200W 功耗墙生产基线（12-21~23 内核同步后重测）

生产档 = 当前 `strata-tp2.service` unit（q6natd q8ple / spec2 / lookup15 / batch2 / MTP draft 专家 q4_0 /
`FNX_PF_QSA_SPLIT=1` / `FNX_ARENA_RESERVE_MIB=512` / `FNX_PF_HCSPLIT_LT=2` / conv-cache 16 GiB / budget 16384）。
引擎 = 12-22 17:24 构建（103,699,424 B），含 12-21~23 工作：Q4_0 down kernel + fused-prefill、prompt expert
stage 定尺寸、QSA block-union FP16 HMMA + shard ring、router-f16 vec port、HC s2 校准（回放：
`patches/split-q40-qsaunion-20261223.patch`）。**功耗墙 200W**（§9 为 150W）。
口径与 §9.2 完全相同（tp2_bench 冷 prompt+nonce、count-up 任务、服务器自报 + sfnx 行）；污染检查 **7/7**。
接力日志：`strata-test/tp2-forensics/relay-200w-1223-0845.log`。

### 10.1 加载与显存（08:47 实启）

| 项 | 值 |
|---|---|
| 加载 | **26.6 s**（引擎自报；systemctl start 墙钟 32.3 s） |
| arena 后显存余量 | card0 924 / card1 510 MiB |
| KV pool | int8，1,445,184 positions free（reserve 512；§9 为 1,220,544 @ reserve 2048） |
| 运行时显存占用 | 21,307 / 21,697 MiB |

加载快于 §9.1（39.6 s）主因页缓存命中（模型本周持续在用），非功耗墙效应；KV pool 变大来自 reserve 2048→512。
prefill 期间双卡贴墙：采样 gpu0 180~212 W / gpu1 183~198 W，空闲回落 54~80 W。

### 10.2 tp2_bench 重测（08:47~08:49）

| prompt | prefill | decode（128 tok） |
|---|---|---|
| 2K | 2,874 tok/s¹ | 205.7 tok/s |
| 8K | **3,707 tok/s** | 215.7 tok/s |
| 32K | **4,318 tok/s** | 213.0 tok/s |
| 128K | **4,240 tok/s** | 210.8 tok/s |

¹ 引擎长时间空闲后的首个请求（时钟爬升/冷路径），属离群值；口径以 8K 及以上为准（同 §9.2）。

decode 长文（32K prompt、900 tok 目标）：**209.4 tok/s**（14.18 ms/轮；900 tok / 303 轮）。
后两跑因任务 EOS 在 292 tok 提前停止（212.3 / 210.8 tok/s，13.89~13.99 ms/轮）——count-up 提前停是任务
固有方差，速率口径不受影响。接受率 97~98%（597/610、84/86、193/197）同 §9.2：count-up 高度可预测，
真实文本接受率仍是 §3 的 47~52%，真实文本 decode 会低于本表——但跨期对比口径相同。

### 10.3 与 150W（§9）对照

| 口径 | decode | prefill 32K / 128K | 加载 | 功耗 |
|---|---|---|---|---|
| 12-17 q6natd·150W（§9） | 207~220 | 3,171~3,517 / 3,547 | 39.6 s | 150W 生产 |
| **12-23 q6natd·200W（本节）** | **205~216** | **4,318 / 4,240** | **26.6 s** | **200W 现生产** |

- **prefill 150→200W：32K +23~36%、128K +20%、8K +17%**（prefill 计算受限，随功耗墙直接扩展）
- **decode 基本持平**（205~216 vs 207~220，噪声区间内）——decode 受显存带宽约束，提功耗墙收益小
- ⚠ 归因注意：本节 = 200W + 12-21~23 新内核，§9 = 150W + 12-17 内核；prefill 提升不能拆分到单一因素。
  需要单因素归因时补测「新内核 @150W」对照组（tp2_bench.py 同口径即可）。

---

## 11. 2026-12-23 spec4 复测与路由器探针（负结论 · 方向定论）

### 11.1 spec4 A/B（Q6 档首测，200W，任务同 §10 口径；临时档位 `--spec 4`，其余同生产）

| 任务 | spec2（基线） | spec4 | Δ |
|---|---|---|---|
| count-up @32K | 209.4 tok/s（14.18 ms/轮，§10） | 254.8 tok/s（19.10 ms/轮；292 tok 任务 EOS 早停） | +21.7%¹ |
| 真实文本 256@8K | **169.4 tok/s**（接受 146/234 = 62.4%，13.74 ms/轮） | **143.5 tok/s**（接受 140/322 = 43.5%，15.38 ms/轮） | **−15.2%** |

¹ count-up 高度可预测（接受率 98.7%），spec4 的大 T 摊薄每轮固定成本 → 表观收益；
真实文本接受率 62.4%→43.5%，复现交接文档 §3「68→48%」的形态。**结论：生产保持 spec 2，spec4 不采用**（新引擎上再确认）。
门控 `--spec-min-p` 仍未测。数据：`tp2-forensics/bench-q6-spec{4,2real}-*-1223-0915.json`。

### 11.2 路由器 GEMV 探针（`strata-build/probe-router/probe_router.cu`，sm_75，2000 迭代，16 切片轮转冷 L2，GPU 独占）

形状 = 生产：N=2048、L=257 行 f32 W（2.1 MB/层）、T∈{1,3,5}；变体 = RR_WPR∈{2,4,8}（每块 4/2/1 行，65/129/257 块）：

| 变体 | T=1 | T=3 | T=5 | 40 层窗口 (T=3) |
|---|---|---|---|---|
| WPR2（现行，65 块） | 6.33 µs | 7.53 µs | 8.84 µs | 0.301 ms |
| WPR4（129 块） | 6.72 | 7.67 | 9.05 | 0.307 |
| WPR8（257 块） | 6.71 | 7.95 | 9.02 | 0.318 |
| 纯读地板 | — | 5.66 µs = 372 GB/s | — | — |

- **GEMV 已在纯读地板的 25~33% 以内，且现行 RR_WPR=2 最优**——「加块并行度/f16 W」的 GEMV 重构方向判死。
- 生产 router 实测 15~19 µs/层（§10 optime 0.61~0.75 ms / 40 层/卡）vs 探针 GEMV 6~9 µs/层：
  **多出 ~7~10 µs/层 = last-block 尾部（topk/job/cache 规划）+ 共享专家块同 launch + 启动开销**，
  合计 ~0.3~0.4 ms/卡/窗口（decode ~3%）——路由路径剩余空间的全部，需先加子计时器归因再决定动不动。低优先。
- 探针踩坑记录：`float* + 字节数` 会按元素缩放（×4），切片轮转必须走 `(const char*)` —— Xid 31 查了两轮才定位。

### 11.3 Q4_0 down 特化核 A/B（补记，eager optime 同轮对照）

`STRATA_Q40_DOWN=1/0`：moe_down@0 0.94（特化）vs 0.86（通用）ms、@1 1.02 vs 0.97——特化核无收益可复现
（跨轮方差 ±0.3 ms 量级）。**默认值不动**；要定论需 2048-token 长程干净 A/B。数据：`strata-q6-optime-{prod,q40off}.log`。

## 12. 2026-12-23/24 Shale prefill 机制移植（三项采纳 · 三项否决 · 32K 冷读 4.76k→5.2~5.5k tok/s）

背景：`github.com/2954-ly/shale` v0.8.2-tp2（同源 Strata 分支，2×2080Ti NVLink TP2）16K 冷 prefill
8,355–9,847 tok/s。逐机制映射到本 fork（真 TP2，Q6 混合档）后单项 A/B（200W、`reused=0` 冷读、
`tp2_bench.py`、交替重复；桌面 Firefox/LCEDA 在跑，绝对值在 4.6~5.5k 波动，故一律同轮对比）。

### 12.1 采纳（已进生产）

| 机制 | 开关 | 32K 冷读 | 8K | 重复 |
|---|---|---|---|---|
| GDN sm_75 Tensor Core 扫描（`m16n8k8`×2，Shale `GDN_MMA_TURING` 同族） | `FNX_PFX_GDN_TC=1` | 4763 → 4965/4955/4988（**+4.2~4.7%**） | +2.1% | 3 |
| MoE prompt MMA 换 `m16n8k8.f16`（Shale 同指令族；m8n8k4 43 TFLOPS → m16n8k8 80 TFLOPS 微基准） | `STRATA_SPLIT_MOE1688`（默认 ON） | 4914 → 5187（**+5.5%**） | 持平 | 3 |
| router 双 f16 TC GEMM（W_hi/W_lo，替代 f32 sgemm） | `FNX_PF_ROUTER_F16=1` | 5147 → 5243（**+1.9%**） | +1.2% | 2 |

生产终态（fresh nonce，200W）：8K **4301** / 32K **5172** tok/s；breakdown 轮（独占）32K 5480。
分段（32K，card0）：moe+sh 2330→**2017ms**（-13%）/ gdn 1037 / attn 693 / qsa 217 / hc 30。

数值验证（非 bit-exact，但确定性不变，漂移在引擎天然带内）：同 prompt 首 token logits——
新路径 vs 基线 max|Δ| 3.06~3.90、top1 同、top10 重 9/10；对照基线 vs decode q8_1 路径（引擎
天然 prefill/decode 差异）max|Δ| 14.47、top10 仅 1/10。MoE 核另有独立块测试（split/非 split、
n=16..128）对 CPU f32 参考 ≤3.8e-6。

### 12.2 否决（勿重试）

| 机制 | 结果 |
|---|---|
| FP16 累加 prefill（Shale `PF_F16ACC_SM75` 同思想，`FNX_PF_F16ACC=1`） | 32K -1.6% / 8K -3.9%（Q6 + cublasLt HC 校准下净负） |
| PF_JOB 64→128（分摊权重反量化） | -5.7% @32K；smem 缩到 27.6KB（2 blocks/SM）版 warmup 必崩非法访存（未定位） |
| QSA indexer 投影 f16 TC GEMM | -0.6~-0.8%（噪声内略负） |
| 共享专家并入 MoE launch（`FNX_PF_EXTRA=2`） | 历史已否决（§5.0BJ，12-19） |

### 12.3 代码与数据

- 补丁：`patches/prefill-sm75-tc-20261224.patch`（引擎仓 `master` 分支 commits f4088e519..8a3b9c781：
  f16→f32 向量化转换 / m16n8k8 MoE 核 / 自适应 draft 常数 env 化 / GDN TC 透传）。
- 数据：`tp2-forensics/{shale-port,shale-bd,moe1688,moe1688-repeat,moe1688-q8logits,routerf16,idx16,pf128,adaptcal*}-*.log|json`；
  过程记录 `TP2-HANDOFF.md` §5.0BU-*。

## 13. 2026-12-26 Q6_K dequant 位一致优化（+2.1~3.0% prefill · 200W）

背景：§12.2 之后 MoE+sh 仍占 32K prefill ~50%；12-23 m1688 把 TC 吞吐近 2× 而段耗时仅 -13.4%，
反解非 TC（dequant/fetch+put + 权重读取 + smem）是主要瓶颈。不改权重布局：Q6_K 权重由 prefill
与 decode 共享且两处硬校验 `row_a == N/256*210`，同时 arena 余量仅 card0 1704 / card1 1023 MiB。

两项位一致改动（仅 `moe_mma.cuh`，引擎仓 commit `a123d4aa7`）：
1. `mm_loadu4` → `__funnelshift_r(w[i+s/4], w[i+s/4+1], (s*8)&31)`：sm_75 PTX **70→20 条**。
2. Q6_K `ds0/ds1/m0/m1` 从 `put()` 提到 `fetch()`，每 k 步只算一次。

⚠️ 纠错记录：初次 funnelshift 漏掉 `w[i+s/4]` 窗口跳跃，吞吐虚高 +5.9% 但首 token logits
完全错乱（KL ~2.8）；经 `FNX_DUMP_FIRST_LOGITS` 抓出并回滚，修正后 20 万随机向量 CPU 位等价 PASS。

A/B（200W，冷读 reused=0，fresh nonce，交替 B/O/O/B，每臂 md5 断言 BASE=`6984e8cf` / OPT=`6c27c57a`）：

| 臂 | 8K tok/s | 32K tok/s |
|---|---:|---:|
| B1 BASE | 4827.7 | 5434.3 |
| O1 OPT | 4897.9 | 5493.6 |
| O2 OPT | 4950.4 | 5541.8 |
| B2 BASE | 4774.9 | 5386.0 |
| **均值** | **4801.3 → 4924.2 (+2.56%)** | **5410.2 → 5517.7 (+1.99%)** |

配对胜率 4/4（relay5，最终 OPT3 md5=`6c27c57a` 与源码严格对应）。另测 200→250W 功耗墙（同为 BASE）：8K 4667.3→5098.3（+9.2%）、
32K 5061.0→5405.6（+6.8%）；生产保持 200W，250W 由用户自定。

数值验证限制：`FNX_DUMP_FIRST_LOGITS` 写的是 spec2 三 draft 位置的 logits 且进程内 `dump_n`
每次启动从 0 重计，两臂启动 timing 不同导致 dump 序号不对齐；4 次尝试均未能对齐同一 prompt
（BASE 臂一次出现空文本响应），故未取得有效 logits 对比。位一致性依据 =
200k 随机向量 CPU 位等价 PASS + `put()`/`fetch()` 保持同一 `__float2half2_rn` 舍入语义。

编译坑：`moe_mma.cuh` 为头文件，CMake 不跟踪到 `moe_mma.cu.o`，须 `touch moe_mma.cu` 后 rebuild。

## 14. 2026-12-26 Decode 自动化优化（graph 预捕获 + 缓存容量，+8~13%）

### 14.1 性能模型纠错（先读）
初版审计把「单卡 470 GB/s 峰值」当每卡饱和度，误判 `moe_gu` 98.9% 饱和。
**TP2 双卡带宽翻倍 = 1232 GB/s 标称**：双卡每窗合计读 3542 MB，带宽算子串行 5.50ms
⇒ 双卡合计有效 **644 GB/s（52.3%）**；含全窗口 12.3ms 仅 **288 GB/s（23.4%）**。
`moe_gu` 实为 836.7 GB/s（67.9%）、`gdn_qkvz` 763.8（62.0%）、`router` 262.5（21.3%）。
⇒ **远未到带宽墙**；分散算子的「可压空间」实为 launch 间隙/调度开销。

### 14.2 逐算子核查与否决
| 算子 | 结论 |
|---|---|
| router (0.46ms 名义空间) | 独立微基准 `decode-auto/micro/router_bench.cu`：`k_gemv_f32` 核本身 **0.371ms/40层**，生产 0.64ms ⇒ 差值 ~0.25ms 是 launch 间隙；f16split 0.388ms 更慢且 max\|d\| 0.228/0.276 超标 → 否决 |
| moe_down (0.41ms) | Q4_0 特化核已在生产（12-21），occ/特化两连败 |
| attn_qkv (0.23ms) | `q8s_gemv_segs` qkv 合并已在生产（12-17） |
| ONEHOP=2 / 250W / PRECAP+SH_FUSE / DRAFT_ADAPT / DEC_QSA_SHARD | 自动化双轮配对全 reject（见 `DECODE-AUTO-PLAN.md` §5） |

### 14.3 已采纳：graph 预捕获 + 缓存容量（零精度风险，纯 env）
- `FNX_PRECAP=1`：NVIDIA 侧自 0.2.9 冻结为 0，AMD 侧默认 1（+18%）。开启后预热 23 captures / 9 graphs / 0.6s。
  双配对实测 8K **+4.47%**（180.2→188.2 tok/s）、32K -0.09%。
- `FNX_PRECAP_GRAPHS=512`（默认 64）：BATCH=2 多会话下 64 容量频繁 LRU 驱逐重捕获（每次 ~10ms）。
  容量梯度三轮配对（`decode-auto/results/G{1,2,3}_*.json`）：

| 轮次 | G256 | G512 | G1024 | G2048 |
|---|---:|---:|---:|---:|
| G1 | +0.69% / +5.82% | +2.13% / **+13.90%** | — | — |
| G2 | — | +7.74% / +9.85% | **+9.78% / +10.78%** | — |
| G3 | — | — | **+12.21%** / +0.50% | -4.07% / -1.10% |

（每格 = 8K / 32K 相对同轮 BASE+BASE2 均值的 decode tok/s 变化）

**合计效果**：8K ~180-195、32K ~178-185 tok/s，相比优化前 8K ~173-180 / 32K ~159-175
**实质提升约 +8~13%**；G2048 反噬故不采用，G512 为两长度最稳健折中。

### 14.4 复现与回滚
- 自动化工具：`decode-auto/run_arm.sh`（单臂 relay + telemetry + trap 恢复 + md5 断言）、
  `decode-auto/analyze.py`（配对符号检验门禁）；计划与全部数据 `DECODE-AUTO-PLAN.md`。
- 生产配置：`deploy/strata-tp2.service` 中 `FNX_PRECAP=1` + `FNX_PRECAP_GRAPHS=512`，
  引擎仍为 OPT3 `a123d4aa7`（`6c27c57a`），200W。
- 回滚：删除上述两行 env + `systemctl --user daemon-reload` + `restart strata-tp2.service`。

### 14.5 生产修复记录（2026-12-27）

12-26 的 decode P0 取证（`FNX_EAGER=1 FNX_OP_TIME=1 FNX_OP_TIME_W=40 FNX_DECODE_STATS=1`）
与长期开启的 `STRATA_LOOP_DEBUG=1` 曾残留在生产 unit 中，导致：
- `FNX_EAGER=1` 强制 decode 走 eager，绕开 `FNX_PRECAP=1` + `FNX_PRECAP_GRAPHS=512` 的全部收益；
- `FNX_OP_TIME` 每 40 窗刷日志、`STRATA_LOOP_DEBUG` 每 256 tok 打印 `loop check`，
  放大日志中 loop/timeout 关键词（曾误判为无限循环复发）。

实际 reasoning-loop 检测（#728 `reasoning_loop_recovery="recover"`）工作正常：
12-26 日志 6 次 `repeated reasoning detected`（均在 2304 tok、coverage≈0.282），
均被低-effort 恢复路径拦下，38 次请求全部 `(stop, cancel=False)` 正常结束，无死循环。

修复：清理上述 5 个调试 env，`deploy/strata-tp2.service` 与本机生产 unit 的 env 完全一致
（仅差本机私有 `STRATA_ALLOWED_HOSTS` 远程访问白名单）；重启 `loaded`、
预热确认 23 captures / 9 graphs 生效，引擎仍 OPT3 `6c27c57a`、200W。
**今后所有 relay 脚本的 `BAK` 必须从干净 deploy 模板取，不得从取证态 unit 保存。**
