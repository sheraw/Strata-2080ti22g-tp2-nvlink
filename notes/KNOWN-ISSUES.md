# KNOWN ISSUES（源码级细节与实验记录）

所有行号以 `SRC/engine/src/split/src/` 为准（fork = github.com/hicaonmb/Strata-2080ti22g-tp2）。

---

## 1. ★ prefill 长 prompt 越界（QSA 两卡 split）—— 本机最大坑（✅ 2026-12-15 已修复）

> **修复状态（12-15）**：根因 = 地址越界 **加上竞态**（`cells` 单缓冲，peer copy 覆盖时对端上一层 attn 还在读）。
> 修法 = 同一 `qsa_flag` 拆两拍同步（先等对端 attn(l-1) 用完 → 才 peer copy → 再等写完屏障），
> 见 `patches/prefill-qsa-peer-sync.patch` 与 `SRC/engine/src/split/src/prefill.cu`。
> 修后 250W 实测 `QSA_SPLIT=1`：prefill 16K/32K/64K/128K = 3919/3983/3994/3923 tok/s 全过、decode +5%（`BENCH.md` §8.1）。
> ⚠ **150W（本机生产功耗墙）下 `QSA_SPLIT=1` 仍是净负**（更早撞功耗墙：prefill 8K 2022 vs 2701）⇒ 生产保持 0，见 §1.6。
> 以下 §1.1~§1.5 保留为根因分析与实验记录。

### 1.1 代码位置

`prefill.cu:1770-1789`：

```cpp
const int active_pools = std::min(max_ctx_ / 4, (pos0[j] + C + 3) / 4);
const int AR = p.attn_dec ? attn_rows() : p.qsa_pf_rows;      // 默认 512
if (p.qsa_flag && C >= 32) {
    const int mid = ((C / 2) / MAXT) * MAXT;                  // C=8192 → mid=4096
    const int my_r0 = c == 0 ? 0 : mid;                       // card1: 4096
    const int my_C  = c == 0 ? mid : (C - mid);               // card1: 4096
    for (int g = 0; g * AR < my_C; ++g) {
        const int off = g * AR, r0 = my_r0 + off;
        const int Tg = std::min(AR, my_C - off);
        qsa_select(p.qidx + (size_t) r0 * 512, b.qsa_pooled[l], b.pg, p.scores,
                   p.cells + (size_t) r0 * qsa_maxsel(), p.ncells + r0,
                   active_pools, gctl, Tg, b.att_ring.card, s,
                   p.qsa_pbuf + (size_t) off * qsa_maxsel(), p.qsa_pnbuf + off);
    }
    if (my_C > 0) {
        // 把本卡算的结果拷到**对端**的 cells —— 偏移用的是全局行号 my_r0
        cudaMemcpyAsync(p.qsa_peer_cells + (size_t) my_r0 * qsa_maxsel(), p.qsa_pbuf,
                        (size_t) my_C * qsa_maxsel() * sizeof(int), cudaMemcpyDefault, s);
        cudaMemcpyAsync(p.qsa_peer_ncells + my_r0, p.qsa_pnbuf,
                        (size_t) my_C * sizeof(int), cudaMemcpyDefault, s);
    }
    const unsigned qseq = ++p.qsa_seq;
    cuStreamWriteValue32((CUstream) s, (CUdeviceptr) p.qsa_peer_flag, qseq, 0);
    cuStreamWaitValue32((CUstream) s, (CUdeviceptr) p.qsa_flag, qseq, CU_STREAM_WAIT_VALUE_GEQ);
}
```

缓冲区：`p->cells = a.take<int>((size_t) pf_c_ * qsa_maxsel())`（`prefill.cu:923`，`pf_c_` = 8192）；
`p->qsa_pbuf = palloc<int>((size_t) half * qsa_maxsel())`，`half = ((pf_c_ + 1) / 2) + MAXT = 4112`（`prefill.cu:925-930`）。

### 1.2 症状与判据

- **第二块满 8192 行**（prompt > ~12K token）时触发；第二块只有 3448 行（11.6K 的情形）**不触发**。
  实测吻合：11,664 tok → OK；16,253 tok → 崩。
- 报错位置**随机漂移**：`prefill: stage copy: an illegal memory access` / `attn wait` / `prefill sync` / `lane rows`。
  因为越界写坏的是相邻 buffer，哪个同步点先读到坏值就在哪报。
- 严重度随参数变化：默认配置下是**可恢复**的 CUDA 错误（引擎自杀重启）；
  `PF_ROWS=4096 + PF_PASS=2` 时升级为**整机锁死**（`Xid 13, Graphics SM Warp Exception, Out Of Range Address` + `Xid 43`）。

### 1.3 证据：是竞态，不只是地址算错

`FNX_PF_STEP_SYNC=1`（每步 `cudaStreamSynchronize`，代码里注释就是 "bisect an illegal access inside the read"）下：

```
16K  一次成功（6286 ms）
32K  连测 3 次全成功：2685 / 2687 / 2673 tok/s
```

⇒ 每步同步就不触发。说明除了边界，还缺"**对端上一层 attention 用完 cells**"的跨卡 event 等待
（当前代码只在写完之后 `wait flag`，写之前没有等对端）。

### 1.4 实验矩阵（都做过，别重复）

| 配置 | 结果 |
|---|---|
| 默认（8192 rows / 4 pass / 384 MiB stage / 3.0 GiB RAM） | ≤11.6K ✓，>12K 可恢复错误 |
| **`FNX_PF_QSA_SPLIT=0`** | **128K ✓（3507 tok/s）** ← 生产 |
| `FNX_PF_ROWS=4096` + `PASS=2` | 加载成功后首个前向 **整机锁死**（Xid 13） |
| `FNX_PF_ROWS=4096`（pass 4） | 连 11.6K 都报错；32K 让引擎连续死 3 次被 server 停用 |
| `FNX_PF_PASS=2`（rows 默认） | 12K 就崩 |
| `FNX_PF_STAGE_MIB=0`（全 in_place） | 进程直接退出，错误移到 `attn wait` |
| `EXPERT_RAM_GIB=4.5` | 32K 让引擎进程退出 |
| `EXPERT_RAM_GIB=6.0` | 能跑，但 decode 98（-35%） |
| `FNX_PFX_ATTN_I8=0` | 对越界**无效** |
| `FNX_RING_F32=1` | 接受率 46→50%，decode 152→114 |
| 换量化（UD-Q4_K_XL / UD-IQ4_NL） | 同样崩 ⇒ **与量化无关** |

### 1.5 根治方案（✅ 12-15 已实施为"两拍 flag"变体；原推演保留如下）

> **实施结果（12-15）**：没有采用下面的 A/B（缓冲扩容/偏移改法），而是用**同一 `qsa_flag` 拆两拍**达到同一目的——
> 在 peer copy **之前**等待对端上一层 attn 用完 `cells`（A 拍：write/wait attn(l-1)），peer copy 之后再做一次
> write/wait（B 拍：写完屏障）。不加新分配、无死锁（两拍都先写后等）。补丁与验证数据见 `patches/prefill-qsa-peer-sync.patch`、`BENCH.md` §8.1。

原推演（二选一，都只需改 1~2 行）：

```cpp
// A. 偏移改成 chunk 内偏移
cudaMemcpyAsync(p.qsa_peer_cells + (size_t) off * qsa_maxsel(), ...
//   ↑ 需要把 off 提到循环外（用 0 基线），并保证对端读的时候知道是 [0, C) 还是 [mid, C)

// B. 把两个 peer 缓冲扩到能装整块
p->qsa_pbuf = palloc<int>((size_t) (pf_c_ + MAXT) * qsa_maxsel());
p->qsa_pnbuf = palloc<int>(pf_c_ + MAXT);
```

无论选哪个，都要在 peer copy **之前**插入对端 `ev_done[l & 1]` 的跨卡 event 等待，否则仍是竞态。
改完的验收：QSA_SPLIT=1 下 32K / 128K 各连测 3 次不崩，且 decode 回到 151。
（✅ 12-15 验收已过：16K/32K/64K/128K 全过，decode ~210@250W。）

### 1.6 修复后的开关选择（12-15 实测，别再用"必须 0"的旧理由）

| 功耗墙 | `QSA_SPLIT` 取值 | 依据 |
|---|---|---|
| **150W（本机生产，用户设定）** | **0** | =1 净负：prefill 2K 1073 vs 1990、8K 2022 vs 2701；decode 8K 161.8 vs 180.1（两卡 split 更早撞 SW Power Cap） |
| 250W | **1** | =1 正收益：prefill 8K +8.7%、128K +11.9%、decode +5%（BENCH §8.1） |

---

## 2. 视觉塔分辨率上限

`mmproj-F16.gguf` 元数据 `image_max_pixels = 307200`，换算 **~300 image tokens（≈554×554）**。

```
# 设 min_tokens=1024 时的真实报错
clip_init: failed to load model '.../Qwen4-35B-A3B-mmproj-F16.gguf':
  load_hparams: image_max_pixels (307200) is less than image_min_pixels (1048576)
mtmd_init_from_file: error: Failed to load CLIP model
⇒ RuntimeError: the vision encoder did not start ... (killed by signal 9 (SIGKILL))
```

- 384 token 也不行（393216 > 307200）
- **不是内存问题**：当时 RAM 空 80 GB、cgroup 无限制；是模型加载期校验失败后 server.py 主动 `proc.kill()`
- 二进制参数名是 `--min-tokens`（server.py 传对了；`load_hparams` 那句 `--image-min-tokens` 是 llama.cpp 的旧文案，**别照抄**）

**对策**：看图前裁块，每块 ≤540×540。实测同样一张面板截图：
整张 → 幻觉（"空间/温度/内存…423"）；裁块 → 正确读出 "vLLM 管理面板 / 解码均速 151 / PREFILL 累计 2913 / 监听 :8096 有响应 / GPU1 ok|100% 69°C"。

---

## 3. 面板（:9000）的三个坑

### 3.1 `kind` 一键两义

- 2026-10-08 起 `kind` = **输出文体**（中文/英文/代码…），`_strata_tail_kind()` 写入
- 2026-12-11 又按 `kind` = **引擎身份**（vllm/tp2/strata/none）写前端 `_KIND = s.kind`
- 结果：文体是"英文"时 `isS=false` ⇒ `renderStrata(S,false)` ⇒ `card.style.display='none'` ⇒ **整张卡片消失**

**修法**：后端 `st.update(engine_kind=engine_kind(), ...)`；前端 `_KIND / 徽标 _kind / 采样 _kd` 三处改读 `engine_kind`。

### 3.2 `requests` 顺序与 `prompt_read`

- sfnx 的 `/metrics.requests` 是**新→旧**（`[0]` 最新）；单卡 Strata 是旧→新（`[-1]` 最新）
- 旧代码 `r0 = reqs[-1]` 在 fork 上永远拿到最旧那条 ⇒ `now - pf_end > 30s` ⇒ prefill 结算闸门永不通过 ⇒ **折线图一个点都没有**
- 且 sfnx 不给 `requests[].prompt_read`（恒 null）⇒ `pf_read=0` 同样卡住闸门

**修法**：`r0 = max(reqs, key=lambda r: float(r.get("time") or 0))`；`prompt_read` 缺失时用 `prompt_total - reused`。

### 3.3 端口写死

`STRATA_PORT = env("STRATA_PORT", "8090")` ⇒ 引擎换到 8096 后卡片全 "—"。
**修法**：`STRATA_PROBE_PORTS`（8090,8096,8095,8094,8091,8092,8093）+ 3 秒重探 + `global STRATA_PORT` 跟随。

---

## 4. 部署侧踩过的坑

| 坑 | 现象 | 修法 |
|---|---|---|
| systemd 找不到 jinja2 | 服务起不来，日志 `ModuleNotFoundError: No module named 'jinja2'` | systemd 的 `python3` 是 `/usr/bin/python3`（3.12），不是 shell 里 WorkBuddy 的 3.13。用 `--user --break-system-packages` 装 |
| ctl 里 `$CURRENT` 不存在 | `strata-ctl.sh: 行 518: CURRENT: 未绑定的变量` ⇒ `set -u` 直接退出、start 半途而废 | 变量名是 `$STATE`（`.strata-current`） |
| `do_stop` 漏掉 service | `strata stop` 去停 8090 的 socat，8096 照跑 | do_stop 同时查 `.strata-current` 与 `.strata-default` |
| `pkill -f '<模式>'` | 命令行自身含模式 ⇒ **杀掉当前 shell**（本机踩过两次） | 用 `pgrep` 取 pid 再 `kill`，或 `pkill -f "[h]f-mirror"` 加字符类 |
| `rm` 是 safe-delete shim | 删大文件只进回收站，`df` 不降，白查"ext4 不释放" | 真删用 `/usr/bin/rm` |
| hf-mirror 下载 | 0.44 MB/s（21.6 GB 要 14 小时） | 换 **ModelScope**：16.26 MB/s（22 分钟）。URL 形如 `https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/<子目录>/<文件>` |

---

## 5. 死机取证清单（以后再遇到先跑这个）

```bash
# 1 是否整机重启
uptime; cat /proc/sys/kernel/random/boot_id; journalctl --list-boots --no-pager | tail -3

# 2 内核死因（重点看 Xid）
sudo journalctl -k -b -1 --no-pager -o short-iso | tail -20
sudo journalctl -b -1 --no-pager | grep -v "TextIndex\|FSMonitor" | grep -c Xid

# 3 排除 OOM / 过温
sudo journalctl -b -1 --no-pager | grep -ciE "Out of memory|killed process"
nvidia-smi --query-gpu=index,temperature.gpu,power.draw --format=csv

# 4 引擎日志死点
tail -20 strata-qwen4-iq4nl-tp2-nvlink.log
```

**判据表**：

| 现象 | 结论 |
|---|---|
| `Xid 13 ... SM Warp Exception: Out Of Range Address` + `Xid 43` | **引擎内核越界（软件）**，不是电源/硬件 |
| `Xid 79` / 掉卡 / 降频 / 机箱重启 | 供电/散热/硬件 |
| 内核日志断档 + 无 OOM + 温度正常 | 驱动/硬件锁死 ⇒ **停手，不要立刻重启验证** |

⚠ `grep -c Xid` 会被 deepin 的 TextIndex 日志污染，务必先 `grep -v TextIndex`。
