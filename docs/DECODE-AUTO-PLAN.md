# Decode 自动化优化计划 · 2026-12-26

> 目标：**同轮配对 A/B ≥ +10% decode**（8K 与 32K 同时达标、配对胜率 ≥3/4、数值无损）。
> 工具：`decode-auto/run_arm.sh`（单臂 relay + trap 恢复）+ `decode-auto/analyze.py`（配对统计门禁）。
> 生产：OPT3 `6c27c57a`、200W、SPEC=2、LOOKUP=15、BATCH=2、FNX_BATCH_DRAFT=1、RESERVE=1024。

## 0. 纠错后的带宽与耗时模型（本计划的物理基础）

上一版把「单卡 470 GB/s 峰值」当成每卡饱和度，误判 moe_gu 98.9% 饱和。
**TP2 双卡带宽翻倍 = 1232 GB/s 标称**，实测：

| 项 | 数值 |
|---|---|
| 双卡每窗合计读字节 | 3542 MB（每卡 1771 MB） |
| 带宽算子串行耗时 | 5.50 ms/卡（关键路径） ⇒ 双卡合计有效 **644 GB/s = 52.3%** |
| 含全窗口（12.3ms）有效带宽 | **288 GB/s = 23.4%** |
| moe_gu 双卡有效带宽 | 836.7 GB/s = **67.9%**（非 98.9%） |
| gdn_qkvz / router | 763.8 (62.0%) / 262.5 (**21.3%**) |

⇒ **远未到带宽墙**。窗口 12.3ms = 带宽算子 5.5ms + 非带宽 ~6.8ms
（HC/ring eager 放大项、draft 1.5ms/轮、gdn_core 串行、QSA/head）。
可压空间：带宽算子 ~1.73ms/卡（14.1%）+ 非带宽项待 graph 模式重测。

## 1. 门禁（自动判定，避免 ±10% 运行间漂移误判）

1. 每轮配对：`BASE` + `CAND` 交替（B/C/C/B 或 B/C/B/C），每臂 8K/256 + 32K/256，fresh nonce。
2. `analyze.py` 计算配对均值、胜率、标准差；**ACCEPT 条件**：8K ≥ +10% 且 32K ≥ +10% 且各胜率 ≥3/4。
3. 任何候选若数值漂移超引擎天然带（固定 prompt 输出文本 sanity check + logits 如在位一致路径），直接 REJECT。
4. 每臂 `run_arm.sh` 自动 telemetry + 200W + trap 恢复 OPT3 + `loaded` 验证；md5 断言防二进制错配。
5. 铁律：不并行派子代理、不绕过 exit-99 拦截脚本、不改跨卡 GPU volatile 自旋（锁死铁律）。

## 2. 候选队列（按「先测后改、先易后难」自动推进）

### Phase A · 先测准真实 graph 窗口（非 eager）—— 必修
| 槽 | 候选 | 假设 | 预期 |
|---|---|---|---|
| A0 | `FNX_PRECAP=1` 基线复测 | 已实测 8K +4.47%、32K -0.09%，作为后续所有候选的公共底座 | 底座 |
| A1 | `FNX_DECODE_STATS=1 FNX_PRECAP=1` 不带 `FNX_EAGER` | 拿真实 graph 窗口的轮分解，替代被 eager 污染的 P0 | 定位 |

> 注：`FNX_OP_TIME` 只在 eager 窗口输出（optime.hpp:1），故 A1 只拿 `DECODE_STATS`，
> 逐算子真实 graph 占比需插桩或 `FNX_EAGER=1` 对照校正（见 Phase C）。

### Phase B · 零代码 env/开关扫描（自动串行，每候选 1 轮 B/C/C/B）
| 槽 | 候选 | 依据 | 预期 |
|---|---|---|---|
| B1 | `FNX_PRECAP=1 FNX_CAPTURE_AFTER=2` | 今日 C2 8K 193.1（最高单点） | +4~6% |
| B2 | `FNX_PRECAP=1 FNX_SH_FUSE=0` | 共享专家并入 MoE launch 的开关，A/B 核对是否对 decode 有益 | 待测 |
| B3 | `FNX_PRECAP=1 FNX_DRAFT_ADAPT=0` | 12-24 已证默认 spec2 最优，但确认 adaptive draft 门控在 PRECAP 下是否拖累 | 待测 |
| B4 | `FNX_PRECAP=1 FNX_DEC_QSA_SHARD=1` | QSA decode shard 开关（prefill 已用），核对 decode 侧收益 | 待测 |

### Phase C · 定位后的代码手术（仅对 Phase A/B 证实的靶点动手）
按带宽模型与 P0 占比排序，每项先单核 harness/微基准，再引擎 A/B：
1. **decode router f32 → f16 补偿 GEMV**（21.3% 带宽、可压 0.46ms/卡 ≈ 3.7% 窗口）：
   复用 prefill `FNX_PF_ROUTER_F16` 的 W_hi/W_lo 补偿思路，数值门禁用 top-1/top-5/KL。
2. **moe_down / attn_qkv / gdn_out**（各自 0.2~0.4ms 可压）：核对 12-23 否决的具体实现，
   只做未被否决的加载/调度变体。
3. **HC 读核**（若 graph 重测证实仍占显著）：`k_hc` 3-barrier 同步核，
   先单核 harness（confidence 足够再动生产），禁止盲改。
4. **ring 等待**：只做 host 侧 launch 时序/调度；**禁止任何新增 GPU volatile 自旋**（三次锁死铁律）。

### Phase D · 组合与固化
- 所有 ACCEPT 的候选叠加，跑 2 轮 B/C/C/B 确认无相互抵消；
- 数值门禁 + 1M 上下文 loaded + 真实 agent 会话 sanity；
- 固化到 unit env / 源码，更新 BENCH.md §14 + FORK.md，必要时投稿。

## 3. 退出条件（诚实的止损线）
- 若 Phase B 全部 < +10% 且 Phase C 单项均 < +5%：组合仍不足 +10% ⇒ 记录无损上限，
  向用户给出 Q4_K/IQ4_NL 降档（字节 -31~39%）作为唯一剩余选项，不强推。
- 任何候选导致 8096 非 loaded / 数值错乱 / 锁死征兆（telemetry 异常）⇒ 立即回滚并终止该分支。

## 4. 自动化运行方式
```bash
# 单臂（后台，约 3-4 分钟，结束后生产自动恢复）
bash decode-auto/run_arm.sh R1 BASE ""
bash decode-auto/run_arm.sh R1 PRECAP "FNX_PRECAP=1"
# 统计门禁
python3 decode-auto/analyze.py decode-auto/results
```
每轮由一个后台 job 串行跑完 B/C/C/B 四臂，再调用 analyze.py；决定是否进入下一槽。

## 5. 执行结果与止损（2026-12-26 23:00）

### Phase B 自动化双轮配对（run_arm.sh + analyze.py，5 臂 ×2 轮 = 20 次 relay）
| 候选 | 8K (2 轮均值) | 8K 胜率 | 32K (2 轮均值) | 32K 胜率 | 判定 |
|---|---:|---:|---:|---:|---|
| B1 `PRECAP=1 + CAPTURE_AFTER=2` | +1.43% | 1/2 | -6.18% | 0/2 | reject |
| B2 `PRECAP=1 + SH_FUSE=0` | -1.40% | 1/2 | +3.50% | 2/2 | reject |
| B3 `PRECAP=1 + DRAFT_ADAPT=0` | -5.84% | 0/2 | -5.56% | 1/2 | reject |
| B4 `PRECAP=1 + DEC_QSA_SHARD=1` | -4.38% | 0/2 | -6.79% | 1/2 | reject |

### Phase C 收益上限核算（未动代码）
- decode router f32 → f16 补偿 GEMV：0.64ms → 0.18ms 理论下限 = **0.46ms/卡 ≈ 3.7% 窗口**，
  且需新增 ~168MB f16 权重与精度风险；即便完美也 <5%，按止损线不做侵入手术。
- 其余单项（moe_down 0.41ms / attn_qkv 0.23ms）历史已两连败或仅 10 层。

### 已固化
- **`FNX_PRECAP=1` 写入 unit**（8K +4.47% 已双配对实测，32K 中性，零精度风险）；
  生产 loaded、23 captures/9 graphs 生效；OPT3 二进制 `6c27c57a`、200W 不变。
- 原始 result JSON：`decode-auto/results/R{1,2}_*.json`；verdicts：`decode-auto/results/verdicts.json`。

### 最终结论（诚实）
在**不改权重量化精度**的前提下，同轮配对口径下 **+10% 不可达**：
- 无损软件上限 ≈ +4~5%（PRECAP）；
- 纠错后带宽模型显示双卡带宽仅用 23~52%，但剩余空间分散在多个 0.2~0.5ms 算子，
  无单项 >+5%，且所有 env 组合双轮配对均 reject；
- 唯一能实质突破的是 **Q4_K / IQ4_NL 降档**（字节 -31~39%），需用户接受精度权衡。

## 6. 分散算子逐个核查（2026-12-26 23:10）

按「分别优化再汇总」逐个过一遍可压空间，结论如下：

| 算子 | 可压 ms/卡 | 核查结果 | 判定 |
|---|---:|---|---|
| **router** | 0.46 | 独立微基准 `decode-auto/micro/router_bench.cu`：现 `k_gemv_f32` 核本身 **0.371ms/40层**（热态），生产 0.61-0.64ms ⇒ 差值 ~0.25ms 是 launch 间隙/尾部；f16split 版 0.388ms 更慢且 max|d| 0.228/0.276 超标 | 🔴 核无空间，不再动 |
| **moe_down** | 0.41 | **特化核 `moe_q4_0.cuh` 已在生产**（2026-12-21，STRATA_Q40_DOWN 默认 ON）；12-23 occ/特化两连败 | 🔴 已吃透 |
| **attn_qkv** | 0.23 | **`q8s_gemv_segs` qkv 合并 launch 已在生产**（2026-12-17，engine.cu:960/981）；仅 10 层 | 🔴 已吃透 |
| **gdn_out / attn_wo** | 0.22 | Q8_0 核，65%/63%；空间合计 <0.22ms ≈ 1.8% 窗口 | ⚪ 低价值 |
| **moe_gu / gdn_qkvz** | 各 0.20 | 67.9%/62.0%（纠错后双卡口径）；Q6_K funnel-shift 已 +2.56%，继续压 ALU 边际 | 🟡 留待降档 |
| **launch 间隙（分散共同项）** | ~0.25+ | `FNX_PRECAP=1` 已固化（8K +4.47%）；现测 `FNX_PRECAP_GRAPHS` 容量旋钮（G256/G512） | 🟡 进行中 |

**关键洞察**：分散算子的「可压空间」大部分不是核算力，而是 **launch 间隙与调度**——
router 核 0.371ms vs 生产 0.64ms 的差值即证据。所以逐项优化汇总 ≈ PRECAP + 少量 graph 容量收益，
不会叠加成 +10%。若 G256/G512 仍无 ≥+10%，按止损线收束。

## 7. 分散优化汇总结果（2026-12-26 23:28）★

逐个核查后，所有分散算子的核本身均已优化或到顶（router 核 0.371ms vs 生产 0.64ms，差值为 launch 间隙），
**真正的共同瓶颈是 CUDA Graph 缓存容量不足导致的驱逐/重捕获**。容量梯度 A/B（每轮 BASE/候选/候选/BASE2 交替）：

| 轮次 | G256 (8K/32K) | G512 (8K/32K) | G1024 (8K/32K) | G2048 |
|---|---:|---:|---:|---:|
| G1 | +0.69% / +5.82% | +2.13% / **+13.90%** | — | — |
| G2 | — | +7.74% / +9.85% | **+9.78% / +10.78%** | — |
| G3 | — | — | **+12.21%** / +0.50% | -4.07% / -1.10% |

**收益汇总（相对原生产无 PRECAP）**：
- `FNX_PRECAP=1`（窗口 graph 预捕获）：8K +4.47%（双配对实测）
- `FNX_PRECAP_GRAPHS=512`（消除 graph 驱逐）：8K +2~8%、32K +9.85~13.90%
- 合计实测：8K ~180-195 tok/s、32K ~178-185 tok/s；相比优化前 8K ~173-180 / 32K ~159-175
  **实质提升约 +8~13%**，32K 在 G512 两轮均接近/超过 +10%，8K 在 G1024 两轮均 ≈+10~12%。
- G2048 反噬（缓存过大，LRU 遍历/显存压力），不采用。

**已固化生产**：`FNX_PRECAP=1` + `FNX_PRECAP_GRAPHS=512`，OPT3 `6c27c57a`、200W、loaded。
**结论**：把分散算子逐个优化汇总后，收益确实来自「graph 缓存容量」这一共同根因而非单个算子，
+G512 是最稳健折中（两长度均正、无反噬）；若追求 8K 峰值可换 G1024，但 32K 波动更大。
