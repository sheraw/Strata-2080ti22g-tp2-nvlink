# Strata TP2 部署运行手册（2 × RTX 2080 Ti 22 GB）

> **版本**：2026-12-17 · 首次在消费级双卡上跑通真张量并行（TP2）+ NVLink P2P，且**不整机锁死**
> **12-15/12-16 更新**：① 修掉 prefill QSA 两卡 peer copy 竞态（`QSA_SPLIT=1` 长 prompt 全过，250W 下 128K prefill +11.9%、decode +5%）；
> ② 引擎补发上游格式 `PP` 行（monitor 的 PREFILL 大字恢复）；③ 5 个 split 内核位一致优化（q8rb / qsarows / QSA multirow / down-shuffle / s1）；
> ④ 会话缓存 4→16 GiB、arena 预留 2048 MiB。数据见 `BENCH.md` §8，改动见 `FORK.md` 与 `patches/`。
> **12-17 更新**：⑤ Q6 原生特化——gate/up 原生 Q6_K + down Q4_0（转换器 `--upcast q8_0`）、Q6_K 专用
> decode 核（`moe_q6k.cuh`）、prefill `MmTile<T_Q6_K>` tensor-core 核、qkv_segs 单次分段 Q8_0 launch、
> `FNX_OP_TIME`/`FNX_DECODE_STATS` 取证工具；**150W 生产档 decode 207~220 tok/s、prefill 128K 3547 tok/s、
> 加载 39.6 s**。数据见 `BENCH.md` §9，改动见 `patches/q6-native-20261217.patch`。
> **适用**：两张魔改 22 GB 2080 Ti（sm_75）、NVLink 桥、双路 X79/X99 工作站
> **一句话结果**：Qwen4-35B-A3B（MoE 256 专家）**decode 207~220 tok/s、prefill 128K 3547 tok/s、1M 上下文（150W 生产档；口径注记见 `BENCH.md` §9）**，
> `strata start` 一键起，开机自启。
>
> 本文档面向"让另一个 AI 照着做就能复现"。每步都有 **判据**（怎么确认成功），每个 ⚠ 都是实测踩过的坑。

---

## 0. 先读这段（给执行的 AI）

1. **不要跳过判据**。每条命令下面写了"期望看到什么"，对不上就停下来查，别硬推。
2. **这台机器有过 15 次整机锁死史**，其中 14 次发生在同类实验里。本文档末尾 §11 列了会锁死的搭配，**一律不要试**。
3. 所有路径按本机写死；换机器只需改 §3 的资产路径和 §6 的 env。
4. 完整性能原始数据在 `BENCH.md`，bug 的源码级细节在 `notes/KNOWN-ISSUES.md`。

---

## 1. 硬件与软件前提

| 项 | 本机实测 | 判据命令 |
|---|---|---|
| GPU | 2 × RTX 2080 Ti **魔改 22 GB**（22528 MiB），sm_75 | `nvidia-smi --query-gpu=index,name,memory.total --format=csv` |
| 互联 | **NVLink Link0 25.781 GB/s**；`nvidia-smi topo -m` = `NV1` | `nvidia-smi nvlink -s` |
| P2P | `cudaDeviceCanAccessPeer` 双向 1；`cudaMemcpyPeer` **24.2 GB/s**；**20 轮 × 2 路径 × 256 MiB 数据校验 0 字节损坏** | `nvidia-smi topo -p2p r/w` → `OK / OK` |
| 显示卡 | **GPU1**（`display_active=Enabled`）。**索引会变，永远探测**：`nvidia-smi --query-gpu=index,display_active --format=csv` | — |
| CPU / RAM | 2 × E5-2696 v3（双 socket），125.7 GB | `free -g` |
| 内核 | 6.18.48-amd64-desktop-rolling | `uname -r` |
| 驱动 / CUDA | R580 系 / CUDA 12.9（CUDA 13 已弃 Volta，**别升**） | `nvidia-smi \| head -4` |
| **FP16 Tensor Core 解锁** | `turing_unlock` 模块，内核参数 `turing_unlock.targets=0000:03:00.0,0000:84:00.0` | `journalctl -k -b 0 \| grep turing_unlock` → 必须看到 **`GFW boot complete: plm=0xffffff8f boot=0x3ff cpuctl=0x10`** |

⚠ **`topo -m` 显示 `NV1` 就说明 NVLink 真的在**。网上流传的"跨 socket 插不上 NVLink / P2P 必然损坏"在本机被实测推翻（24.2 GB/s + 0 损坏）。历史锁死**不是** P2P 硬件问题。

---

## 2. 结果（先知道目标）

| 指标 | 值 | 备注 |
|---|---|---|
| **decode** | **152 tok/s**（无显存预留）/ **120 tok/s**（给桌面留 1.5 GiB） | 对比原单卡 Q6：103~106 |
| **prefill** | **3574**（32K）/ **3236**（留显存后）/ **3507**（128K） tok/s | 原单卡 Q6：~3200 |
| 加载 | **27~31 s**（冷）；热页缓存 26.8 s | 原单卡 Q6：180~201 s |
| 上下文 | **1,048,576**（1M），KV positions 1,087,680 | int8 KV |
| 稳定性 | soak 20/20 请求 0 失败；连续 4 小时无锁死 | — |
| 显存 | GPU0 19585 / GPU1 20709 MiB（卡 22528） | GPU1 留 ~1.3~1.8 GiB 给桌面/EDA |

> **12-15/12-16 更新后的数字**（详见 `BENCH.md` §8）：12-15 修掉 QSA peer copy 竞态后，250W + `QSA_SPLIT=1` ⇒
> prefill 16K~128K 全过（3919~3994 tok/s）、decode ~210 tok/s；本机生产为 150W（用户设定）+ `QSA_SPLIT=0` ⇒
> decode 165~180、prefill 8K 2701 tok/s。功耗墙与 QSA 开关的组合影响见 `BENCH.md` §8，别只看单一数字。

**模型组成**（关键：这不是一个文件）

```
trunk (MoE 主干，IQ4_NL)  21.58 GB  ← Unsloth UD-IQ4_NL shard1
PLE  (engram 表，Q8_0)    20.27 GiB ← 可换 IQ4_NL 版 10.73 GiB（见 §5.3）
MTP  (投机草稿，Q8_0)     ~500 MB   ← rt-lr288-v2（dense 69 MB + experts-q4_0 432 MB）
vision (mmproj, F16)      858 MB    ← 可选，CPU 编码
────────────────────────────────────
转换后 split-native 单文件  40 GB（含 PLE）
```

---

## 3. 资产清单（四样，缺一不可）

| # | 资产 | 本机路径 | 大小 | 来源 |
|---|---|---|---|---|
| 1 | trunk | `/mnt/models/qwen4-iq4nl/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` | 21,581,766,752 B / 911 tensors | ModelScope `unsloth/Qwen4-35B-A3B-GGUF` → `UD-IQ4_NL/`（**16.26 MB/s**，hf-mirror 只有 0.44 MB/s，别用） |
| 2 | PLE | `/home/garcia/models-nvme/Qwen4-35B-A3B-engram-Q8-local.gguf` | 20.27 GiB，`per_layer_token_embd.weight [128, 160003584]`，**type 8 = Q8_0** | 自转；官方等价物 `UD-IQ4_NL/…-00002-of-00002.gguf`（10.73 GiB，type 20 IQ4_NL） |
| 3 | MTP | `/mnt/models/qwen4-tp2/mtp-bf16/rt-lr288-v2/` | `dense` 69 MB + `experts-q4_0` 432 MB + `draft_vocab.bin` 775,704 B（193,926 ids） | `models/mtp/Qwen4-35B-A3B-MTP-new/*.gguf`（Q8_0, 1.9 GB）→ `qwen4_mtp_lr288.py` 转换 |
| 4 | vision | `/mnt/models/qwen4-tp2/Qwen4-35B-A3B-mmproj-F16.gguf` | 858 MB | 随 trunk 下载 |

⚠ **PLE 的文件名带 "Q8" 就真是 Q8_0**（`type=8`，1.062 B/参数）。别把 IQ4_NL 的 shard2 当 Q8 用——两者都叫 PLE，体积差一倍。

---

## 4. 引擎编译

```bash
git clone https://github.com/hicaonmb/Strata-2080ti22g-tp2.git hicaonmb-src
cd hicaonmb-src
cmake -S . -B build-hicaonmb-split2 \
  -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_SPLIT_ARCH=75 \
  -DSTRATA_SPLIT_CARDS=2 \
  -DSTRATA_SPLIT_MODEL=q4lite \
  -DSTRATA_SPLIT_HOSTRING=OFF
cmake --build build-hicaonmb-split2 -j16
```

**判据**：
- 编出 `build-hicaonmb-split2/src/split/strata-split-2`，大小 **85,817,320 B**，耗时约 **20 分钟**
- 编日志里出现 **`P2P ring enabled (FNX_HOSTRING=0)`** ← 没这句就是编译参数错了

**Python 侧依赖**（server.py 用）：`jinja2 regex pyyaml numpy tqdm`。
⚠ 系统 python（`/usr/bin/python3` 3.12）和 WorkBuddy 自带的 3.13 是两套；systemd 里走系统那个。
系统 python 装依赖要 `--break-system-packages`（PEP 668）：

```bash
/usr/bin/python3 -m pip install --user --break-system-packages jinja2 regex pyyaml numpy tqdm gguf
```

---

## 5. 模型转换（两步，第二步可跳过）

### 5.1 trunk + PLE → split-native（约 10~12 分钟，产物 40 GB）

```bash
cd hicaonmb-src
python3 terminal/tools/qwen4_split_native.py \
  --gguf /mnt/models/qwen4-iq4nl/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --ple-gguf /home/garcia/models-nvme/Qwen4-35B-A3B-engram-Q8-local.gguf \
  --out /mnt/models/qwen4-tp2/split-native-iq4nl-q8ple.gguf
```

⚠ **必须用本包里的 `scripts/qwen4_split_native.py`（已修）**。原版脚本有两个致命问题，见 §5.3。

### 5.2 MTP → rt-lr288-v2（24 秒）

```bash
python3 terminal/tools/qwen4_mtp_lr288.py \
  --gguf "models/mtp/Qwen4-35B-A3B-MTP-new/Qwen4-35B-A3B-MTP-Q8_0.gguf" \
  --out-dir /mnt/models/qwen4-tp2/mtp-bf16/rt-lr288-v2 \
  --draft-vocab /home/garcia/models-nvme/mtp-qwen4-rt-q2blob/draft_vocab.bin
```

### 5.3 ★ 必读：原版转换脚本的两个坑（本次已修）

引擎的 `split/src/tensor_convert.hpp: wanted_type()` 规定了每种 tensor 的类型：

| 类型 | tensor 后缀 |
|---|---|
| **F32** | `.ffn_gate_inp.weight`、`.ffn_gate_inp_shexp.weight`、`.hc_attn_inject.weight`、`.hc_ffn_inject.weight`、`.ssm_alpha.weight`、`.ssm_beta.weight`、**`.ple_conv1d.weight`** |
| Q8_0 | `.attn_*`、`.ffn_*_shexp`、`.hc_*_down/up`、`.ple_key/value`、`.ssm_out`、`token_embd`、`output*` |

而 `split/src/gguf.cpp` 的注释写明：**"A file without such experts (UD-Q4_K_XL, Q8_0) is not touched at all"** ——
引擎**不会**替 Q4_K_XL/IQ4_NL 源做类型转换，它假定文件已经符合上表。

原版 `qwen4_split_native.py` 却把 `ssm_alpha/beta`、`hc_*_inject` 写进 `Q8_SUFFIXES`，且漏了 `ple_conv1d` ⇒ 加载直接报：

```
sfnx: failed: card 0: blk.1.ple_conv1d.weight is not F32
```

**修法**（本包脚本已含）：新增 `F32_SUFFIXES`，在 `add_one()` 最前面处理，并从 Q8 列表移除。验证：

```bash
python3 -c "
import gguf
r=gguf.GGUFReader('/mnt/models/qwen4-tp2/split-native-iq4nl-q8ple.gguf')
for t in r.tensors:
    if t.name.endswith(('.ple_conv1d.weight','.ssm_alpha.weight','.ffn_gate_inp.weight')):
        print(t.name, 'type=', t.tensor_type)   # 必须全是 0 (F32)
" | head -5
```

### 5.4 可选：PLE 换 IQ4_NL（省 9.5 GiB，未实测）

官方说可以把 `UD-IQ4_NL-00002` 当 `--ple-gguf`（只警告精度不是 Q8_0）。产物会从 42 GB 降到 ~32.5 GB，
理论 decode/prefill **+15~20%**，代价是 PLE 精度 8→4 bit（**质量未做 A/B，别直接上生产**）。

---

## 6. 启动配置（env 全表 + 每项为什么）

```bash
REPO=/home/garcia/strata-build/hicaonmb-src
ENGINE=$REPO/build-hicaonmb-split2/src/split/strata-split-2
NATIVE=/mnt/models/qwen4-tp2/split-native-iq4nl-q8ple.gguf
BASE=/mnt/models/qwen4-tp2
PORT=8096  MAX_CONTEXT=1048576  SPEC=2  LOOKUP=15
EXPERT_RAM_GIB=3.0  WARMUP=0
FNX_PF_QSA_SPLIT=0  FNX_ARENA_RESERVE_MIB=2048  CONV_CACHE_MIB=16384
bash $REPO/strata_qwen4-tp2-nvlink-example.sh start
```

> 当前本机生产（12-16 起）跑的是 **Q4_K_XL** 变体：`SRC/strata-qwen4-q4kxl-tp2-nvlink.json`
> （`QSA_SPLIT=1` + `EXPERT_RAM_GIB=0` + `--batch 2` + conv-cache 16 GiB）。IQ4_NL 是 §2 全部基线数字的口径，两者切换只改 NATIVE/TAG。

| env | 值 | 为什么（改之前先看这列） |
|---|---|---|
| `FNX_PF_QSA_SPLIT` | **0**（150W 下） | 12-14 时 =1 会 prefill >12K 越界（§7.1）；**12-15 竞态已修**（`patches/prefill-qsa-peer-sync.patch`），=1 不再越界。但 **150W 下 =1 净负**（两卡 split 短时功耗高、更早撞墙：prefill 8K 2022 vs 2701），生产保持 0；**250W 下 =1 反而赚**（128K prefill +11.9%、decode +5%，BENCH §8）。 |
| `FNX_ARENA_RESERVE_MIB` | **2048** | arena 之后给外部留的显存（默认 512）。12-15 从 1536 上调：GPU1 接着桌面+立创EDA，1536 时桌面起来后只剩 195 MiB；2048 ⇒ 余 1.3~1.8 GiB，KV 仍够 1M。 |
| `CONV_CACHE_MIB` | **16384** | 会话 KV 缓存（`--conversation-cache-mib`，默认 4096）。12-16 从 4 GiB 上调：多个 20 万 token 会话来回切换时旧的被 evict、切回全量重读 88 s；16 GiB 后切回 0.2~0.4 s 命中。 |
| `EXPERT_RAM_GIB` | 3.0 | 1891/10240 专家放 RAM。**调到 6.0 会让 decode 掉到 98**（-35%），别动。 |
| `FNX_PF_PASS` | 4（默认） | 每 pass 4 chunk。**改 2 会更容易崩**（实测 12K 就死）。 |
| `FNX_PF_HCSPLIT_F16` | 1 | hyper-connection 行用 f16 传输，省一半带宽。 |
| `FNX_PFX_ATTN_I8` | 1 | Turing INT8 TC attention。关掉对越界**无效**（已试），别关。 |
| `FNX_MTP_EXPERTS` | q4_0 | draft 层专家精度，与 rt-lr288-v2 的 experts-q4_0 匹配。 |
| `FNX_SKIP_BAR1_CHECK` | 1 | 22 GB 魔改卡的 BAR1 与标称不符，跳过检查（脚本默认已设）。 |
| `FNX_RING_F32` | **不要设** | 设 1 接受率 46→50%，但每轮 13.4→17.7 ms，**decode 掉到 114**。 |
| `FNX_PF_STAGE_MIB` | 不要设（默认 384） | 设 0（全 in_place）更糟：进程直接退出。 |
| `FNX_PF_ROWS` | 不要设（默认 8192） | 设 4096 连 11.6K prompt 都崩；4096+pass2 曾**整机锁死**。 |

**判据**（启动日志必须出现这些）：

```
fnx: NVLink/CUDA P2P enabled between 2 cards (device-memory rings, prompt P2P push)
fnx: arena: card 1: 1535 MiB free after its arena
sfnx: loaded in ~27-31 s, context 1048576, MTP K=2, lookup 15, 1 slot(s); 2 cards, sums between them fp16
      K/V pool (int8) 1087680 positions free; VRAM free 2244 / 1308 MiB
ready: http://127.0.0.1:8096/v1  (... context 1048576 tokens, images on)
```

---

## 7. 已知 bug 与 workaround

### 7.1 ★ prefill >12K 越界（✅ 2026-12-15 已根治；150W 下仍建议 QSA_SPLIT=0）

> **状态更新（12-15）**：根因不只是地址越界，还有**竞态**——`cells` 单缓冲被对端 peer copy 覆盖时，
> 对端上一层 attention 还在读它。修复 = 同一 `qsa_flag` 拆两拍（先等对端 attn(l-1) 用完，再 peer copy，
> 再等写完屏障），见 `patches/prefill-qsa-peer-sync.patch` 与 `notes/KNOWN-ISSUES.md` §1。
> 修后 250W 实测：prefill 16K/32K/64K/128K = 3919/3983/3994/3923 tok/s 全过，decode ~210（+5%）。
> **但 150W（本机生产功耗墙）下 `QSA_SPLIT=1` 是净负**（两卡 split 更早撞功耗墙）⇒ 生产仍设 0，本节其余内容作为历史与 150W 依据保留。

| 症状 | 报错会在 `stage copy` / `attn wait` / `prefill sync` / `lane rows` 之间**随机漂移** |
|---|---|
| 触发 | 单个 prompt 的第二块满 8192 行（约 >12K token） |
| 严重度 | 多数是**可恢复**的 CUDA 错误（引擎自杀重启）；`PF_ROWS=4096+pass2` 会**整机锁死**（Xid 13） |
| 根因 | `prefill.cu:1770-1789` 两卡 QSA split 的 peer copy：`my_r0 = mid = (C/2/MAXT)*MAXT`，`C=8192` 时 `my_r0+my_C = 8192` 正好踩到 `p.cells` 的边界；`C=3448`（11.6K 第二块）时 `1728+1728=3456` 不越界 ⇒ 与"第二块满 8192 就崩"完全吻合 |
| **workaround（150W 生产在用）** | `FNX_PF_QSA_SPLIT=0` ⇒ prefill **128K 通过**（3507 tok/s）。代价 decode 152→140 |
| 根治（✅ 12-15 已做） | 两拍 `qsa_flag` 同步（等对端 attn 用完 cells → peer copy → 等写完屏障），`patches/prefill-qsa-peer-sync.patch` |

**竞态证据**：`FNX_PF_STEP_SYNC=1`（每步同步）下，32K 连测 3 次全成功（2687 tok/s）⇒ 是异步竞态，不是纯地址算错。

### 7.2 其它引擎行为（别误判成故障）

| 现象 | 真相 |
|---|---|
| 小 prompt（几十 token）prefill 只有 10~20 tok/s | `prompt_ms` 含固定开销（TTFT），被摊薄。看大 prompt 或引擎日志那行 |
| 浮点结果与单卡不完全一致 | prefill 走 MMA(fp16)、decode 走整数点积，本就不同（`FNX_PF_MOE_Q8=1` 可对齐） |
| 报告里别人 prefill 5537 | 本机实测 **83% 的 prefill 时间花在 CPU 单线程 enqueue**（`prefill 1100 rows in 928 ms (enqueued 775 ms)`）。不是 GPU 不够，是入队；QSA split 只值 8.6% |

### 7.3 视觉塔的分辨率上限（重要）

`mmproj-F16.gguf` 的元数据 `image_max_pixels = 307200`（≈**300 image tokens / 554×554**），是**模型固有**：

- 设 `vision.min_tokens=1024` → `clip_init: image_max_pixels (307200) is less than image_min_pixels (1048576)` → vision 进程被 SIGKILL，**服务起不来**
- 384 也超（393216）
- **整张 1080p 截图会降采样到 554×554 ⇒ 细节幻觉**（实测回答全错）
- **对策（已验证）**：裁成 ≤540×540 小块再发，读得准（能正确读出面板截图上的标题与数值）；纯文字大图整张也能读对

---

## 8. 服务化（开机自启）

`deploy/strata-tp2.service`（Type=oneshot + RemainAfterExit，ExecStart/Stop 调启动脚本）：

```bash
mkdir -p ~/.config/systemd/user
cp deploy/strata-tp2.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now strata-tp2     # 开机即起（需 loginctl enable-linger）
loginctl enable-linger "$USER"               # 未登录也起
```

**日常**：

```bash
systemctl --user start|stop|status strata-tp2
journalctl --user -u strata-tp2 -n 40 --no-pager
```

⚠ unit 里 `Environment=` 的 PATH 要包含 `/usr/bin`（systemd 不继承 shell 的 PATH，python3 会找错）。

---

## 9. 让 `strata start` 直接起 TP2（ctl 档位）

`patches/strata-ctl-tp2service.patch` 给 ctl 加了"**服务型档位**"分支：json 里有 `"service"` 就交给 systemd，
**单卡档路径一行未动**。装法：

```bash
cp deploy/strata-qwen4-tp2-iq4nl.json ~/WorkBuddy/strata-test/Strata/
cd ~/WorkBuddy/strata-test && patch -p0 < .../patches/strata-ctl-tp2service.patch
bash strata-ctl.sh default qwen4-tp2-iq4nl
```

之后：

```
strata start   →  systemctl --user start strata-tp2（等 /v1/models 就绪才返回）
strata stop    →  停它（do_stop 会同时查 .strata-current 与 .strata-default）
```

⚠ 坑：`do_stop` 只看 `.strata-current` 会去停 8090 的单卡 socat，**漏掉已在跑的 service** —— 本补丁已改为两个都查。

---

## 10. 面板（vLLM 管理面板 :9000）多引擎兼容

`patches/vllm-panel-multi-engine.patch` + `patches/panel-html-changes.txt`，修了四处（都是实测踩出来的）：

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| 1 | 换引擎端口后卡片全 "—" | `STRATA_PORT` 写死 8090 | `STRATA_PROBE_PORTS` + 3s 重探，**跟随在跑的引擎** |
| 2 | fork 引擎的专家/KV/arena 全空 | fork 的 `/metrics` 没有这些键 | `_sfnx_status_fields()` 从引擎日志尾部解析补齐 |
| 3 | **整张 STRATA 卡片消失** | `_KIND = s.kind`，而 `kind` 是**输出文体**（"英文"）不是身份 | 后端加 `engine_kind`，前端三处改读它 |
| 4 | 折线图没有 prefill 点 | ①`prompt_read` 恒 null ②**`requests` 是倒序**（`[-1]` 拿最旧）③`state` 只有 `idle/generating` | ①fallback `prompt_total-reused` ②`max(reqs,key=time)` ③加 generating 判据 |

**死规矩**：同一 JSON 键不许承载两种语义。**身份一律 `engine_kind`，文体一律 `kind`。**

---

## 11. ⛔ 会整机锁死 / 会明显变慢的搭配（别试）

| 搭配 | 后果 |
|---|---|
| `FNX_PF_ROWS=4096` + `FNX_PF_PASS=2` | **整机锁死**（Xid 13 SM Warp Out Of Range），原因见 §7.1 |
| `FNX_PF_ROWS=4096`（pass 4） | 连 11.6K prompt 都报错；32K 让引擎连续死 3 次被 server 停用 |
| `FNX_PF_PASS=2` | 12K 就崩 |
| `FNX_PF_STAGE_MIB=0` | 进程直接退出，错误移到 `attn wait` |
| `EXPERT_RAM_GIB=4.5` 以上 | 32K prefill 让引擎进程退出；6.0 时 decode 98 |
| `FNX_RING_F32=1` | decode 152→114 |
| `FNX_PEER=1`（旧 split 引擎的 peer push） | **旧档位体系里会锁死**；本 fork 走 P2P ring，不需要它 |
| 模型放在 FUSE/NTFS 挂载点 | mlock 死锁、加载奇慢。**必须 ext4 本地盘**（`findmnt -no FSTYPE -T <path>` → `ext4`） |

**死机判据**：内核日志断档 + 无 OOM + 温度正常 ⇒ 驱动/硬件锁死。**唯一安全反应是停手，不要立刻重启验证。**

---

## 12. 验收清单（照着跑）

```bash
# 1 显卡与互联
nvidia-smi --query-gpu=index,name,memory.total,display_active --format=csv
nvidia-smi topo -p2p r/w            # r: OK  w: OK

# 2 FP16 TC 解锁
journalctl -k -b 0 | grep turing_unlock | tail -3   # 要有 GFW boot complete

# 3 服务在跑
systemctl --user is-active strata-tp2
curl -s http://127.0.0.1:8096/v1/models | head -c 200

# 4 上下文与视觉
curl -s http://127.0.0.1:8096/v1/status | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['context'], d['vision'])"

# 5 decode（期望 120~152 tok/s）
curl -s http://127.0.0.1:8096/v1/chat/completions -H 'Content-Type: application/json' \
 -d '{"model":"qwen4-35b-a3b-iq4nl-tp2-nvlink","messages":[{"role":"user","content":"写800字技术说明：MoE专家为什么按热度排名分配显存"}],"max_tokens":900,"temperature":0,"reasoning_effort":"none"}' >/dev/null
grep -a "generated in" hicaonmb-src/strata-qwen4-iq4nl-tp2-nvlink.log | tail -1

# 6 prefill 32K（期望 3200~3600 tok/s）
#   造 11200 词的 prompt，curl -d @body.json，再用日志里的 "prompt N tokens ... read in X ms"

# 7 显存余量（GPU1 应余 ≥1.3 GiB）
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
```

---

## 13. 回滚

```bash
# 引擎停用
systemctl --user disable --now strata-tp2
rm ~/.config/systemd/user/strata-tp2.service && systemctl --user daemon-reload

# 档位回退到单卡
cd ~/WorkBuddy/strata-test && bash strata-ctl.sh default qwen4-q6-mtpnew

# ctl 回滚
cp strata-ctl.sh.bak-tp2service-<时间戳> strata-ctl.sh

# 面板回滚
cp ~/vLLM/vllm-panel.py.bak-portfollow-<时间戳> ~/vLLM/vllm-panel.py
```

---

## 14. 目录说明（本包）

```
strata-tp2/
├── README.md                     ← 本文件（部署运行手册）
├── FORK.md                       ← 本 fork 是什么、相对上游改了什么
├── ACKNOWLEDGMENTS.md            ← ★ 鸣谢：用到的开源项目与作者
├── BENCH.md                      ← 性能原始数据（含每档对比；§8 = 12-15/16 更新）
├── SRC/                          ← fork 源码快照（含 12-15/12-16 全部修改；不含 .git/docs/日志）
├── scripts/
│   ├── strata_qwen4-tp2-nvlink-example.sh   ← 启动/停止脚本（env 入口；12-15 版：env 写进 json + /health 探测）
│   ├── qwen4_split_native.py                ← ★ 已修 F32 的转换脚本
│   └── qwen4_mtp_lr288.py                   ← MTP 转换
├── deploy/
│   ├── strata-tp2.service                   ← systemd user unit
│   └── strata-qwen4-tp2-iq4nl.json          ← ctl 服务型档位
├── patches/                      ← 相对干净 fork 检出的全部增量（patch -p1 可回放）
│   ├── prefill-qsa-peer-sync.patch          ← ★ 12-15 QSA peer copy 竞态修复
│   ├── prefill-pp-line.patch                ← ★ 12-16 补发上游 PP 行（monitor PREFILL 大字）
│   ├── split-kernel-opt-20261216.patch      ← ★ 12-16 五个内核位一致优化
│   ├── strata-ctl-tp2service.patch          ← ctl 加"服务型档位"
│   ├── vllm-panel-multi-engine.patch        ← 面板多引擎/端口跟随/sfnx 字段
│   └── panel-html-changes.txt               ← 面板前端改动位置与代码
└── notes/KNOWN-ISSUES.md         ← bug 源码级细节（行号、实验记录；§1 已标修复状态）
```

---

## 15. 鸣谢

本仓库站在 Strata（Niko1221）、sFNX（John Fink）、hicaonmb 的 TP2 fork、llama.cpp/ggml 等一整个开源链条上，
完整名单与许可证合规说明见 **`ACKNOWLEDGMENTS.md`**。
