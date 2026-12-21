# Qwen4-35B-A3B (2× RTX 2080 Ti NVLink): TP2 Full Tensor-Parallel Split (`IQ4_NL`) vs Layer Split Benchmark Report

## Test Environment & Configuration

- **Hardware**: 2× NVIDIA GeForce RTX 2080 Ti (22 GB each, 44 GB VRAM total), NVLink (`NV2`, ~50 GB/s bidirectional), kernel booted with `iommu=pt` (`identity` passthrough mode)
- **Unified Conditions**: 1M context (`--max-context 1048576`), `int8` KV Cache, official `Q8_0` PLE (host RAM resident), `MTP v2` draft layer (`--spec 2`, `rt-lr288-v2`), `cache=0` (zero prefix/KV reuse), `256` tokens original generation per tier (`temperature=0`, `enable_thinking=False`)
- **TP2 Full Tensor-Parallel Split (`strata-split-2`)**:
  - Build flags: `-DSTRATA_SPLIT_MODEL=q4lite -DSTRATA_SPLIT_HOSTRING=OFF` (NVLink CUDA P2P direct copy; `ring_ce` / `hg_in` / `rg_in` / `arecv` all in VRAM)
  - Kernel-level optimizations:
    1. `QSA` active-block trimming (`active_pools` replacing fixed `max_ctx/4`) + dual-GPU split `QSA` selection (exchanging `cells` over NVLink)
    2. `QSA` **32-row Q SMEM-resident + 16-page (768 keys) per-CTA** Tensor Core scorer (`47,872 B` SMEM, 0 spills, reducing global Q reads and `f32→f16` conversions by 16×)
    3. `QSA scores` 16-bit (`uint16_t`) compression + `qsa_pf_rows = 512`
    4. `k_idx_select` warp-coalesced memory access refactor (6× faster) + 2-pass 16-bit Radix Select
    5. Turing `sm_75` native INT8 Tensor Core attention (`mma.sync.aligned.m8n8k16.s8` + `sm_75` register software prefetch pipeline, `FNX_PFX_ATTN_I8=1`) + skipping redundant D2D attention receive copy under P2P (`FNX_PFX_ATTN_DMA=0`)
    6. **Turing `sm_75` Tensor Core GDN chunk scan + fused tail Norm** (`engine/src/split/src/gdn_tc_prompt.cuh`: `mma.sync.aligned.m16n8k8.f32.f16` replacing `m16n8k16`, single-buffered shared memory `63,504 B <= 64 KiB`, directly fusing `k_gdn_pf_norm_own`)
    7. **Long-context Decode QSA full-SM parallel refactor** (`engine/src/split/src/qsa.cuh`: `k_idx_score_tc_dec` using Tensor Core across 8 pages for `T<=4`, `k_idx_sel_h1/pick1/h2/pick2/emit` driving all 68 SMs with 32 blocks/row and 8-warp private histograms, cutting 800K Decode QSA selection from `6.99 ms/step` down to `1.65 ms/step`)
  - Launch script: `strata_qwen4-tp2-nvlink.sh`
    - `QUANT=iq4nl` (default, `split-native-iq4nl-q8ple.gguf`): `FNX_EXPERT_RAM_GIB=3.0` (1,821 / 10,240 ≈ 18% cold experts in RAM, remaining in VRAM/Arena)
- **Layer Split (`strata`)**:
  - Setup: 20+20 layer split (GPU 0: layers 0–19, GPU 1: layers 20–39), `UD-IQ4_NL` trunk + `Q8_0` PLE
  - Launch script: `strata_qwen4-1m.sh`

---

## Full-Range Benchmark Comparison (Same Rig, Same Scripts, Zero Cache Reuse)

| Context Tier | Metric | Layer Split (`IQ4_NL`, 20+20) | **TP2 NVLink Final (`IQ4_NL`, Retested)** | Comparison |
|---|---|---|---|---|
| **Short Chat** (common tasks / long outputs) | Decode | ~129.7 tok/s | **186.4 – 237.0 tok/s** (TTFT 0.42 s) | **TP2 +44% to +83% faster** |
| **32K** (31,147 tok) | Prefill | 2,953 tok/s (10.55 s) | **5,537 tok/s (5.62 s)** | **TP2 +87.5% faster** |
| | Decode | 124.9 tok/s | **164.9 – 180.1 tok/s** | **TP2 +32% to +44% faster** |
| **200K** (194,688 tok) | Prefill | 3,651 tok/s (53.33 s) | **5,549 tok/s (35.08 s)** | **TP2 +52.0% faster (saves 18.3 s)** |
| | Decode | 115.4 tok/s | **171.6 tok/s** | **TP2 +48.7% faster** |
| **500K** (486,618 tok) | Prefill | 3,418 tok/s (142.37 s) | **5,074 tok/s (95.90 s)** | **TP2 +48.4% faster (saves 46.5 s)** |
| | Decode | 106.7 tok/s | **159.1 tok/s** | **TP2 +49.1% faster** |
| **800K** (778,548 tok) | Prefill | 3,151 tok/s (247.05 s) | **4,663 tok/s (166.95 s)** | **TP2 +48.0% faster (saves 80.1 s!)** |
| | Decode | 101.0 tok/s | **146.1 – 158.3 tok/s** | **TP2 +44.7% to +56.7% faster** |

---

## Optimization Progression (TP2 from Baseline to Final)

| Stage | 32K Prefill | 200K Prefill | 500K Prefill | 800K Prefill | 800K Decode |
|---|---|---|---|---|---|
| 1. Initial HOSTRING (host RAM relay, no MTP) | 3,359 tok/s | 2,803 tok/s | 2,148 tok/s | 1,691 tok/s | — |
| 2. Enabled MTP + NVLink Ring P2P | 3,741 tok/s | 3,169 tok/s | 2,341 tok/s | 1,821 tok/s | — |
| 3. `IQ3_S` all-VRAM + all-exchange P2P + `PASS=4` | 4,010 tok/s | 3,391 tok/s | 2,482 tok/s | 1,919 tok/s | — |
| 4. + QSA active-block trim + 2-card split + single-Q `score_tc` | 4,289 tok/s | 3,865 tok/s | 3,182 tok/s | 2,574 tok/s | — |
| 5. + `sm_75` INT8 Tensor Core Attention + 2-pass Radix | 4,921 tok/s | 4,595 tok/s | 3,564 tok/s | 2,818 tok/s | — |
| 6. + QSA 64-row × 48-key large-tile scorer | 4,921 tok/s | 4,731 tok/s | 3,728 tok/s | 2,982 tok/s | — |
| 7. + `k_idx_select` warp-coalesced access + zero redundant D2D | 5,054 tok/s | 4,875 tok/s | 4,377 tok/s | 3,978 tok/s | 101.4 tok/s |
| 8. + `QSA scores` 16-bit compression + `qsa_pf_rows=512` | 5,054 tok/s | 4,875 tok/s | 4,469 tok/s | 4,029 tok/s | 102.7 tok/s |
| 9. + `sm_75` Tensor Core GDN chunk scan (`IQ4_NL`) | 5,300 tok/s | 5,044 tok/s | 4,512 tok/s | 4,096 tok/s | 97.1 tok/s |
| 10. + Q-resident 16-page `QSA` scorer + fused `GDN TC` tail norm | **5,637 tok/s** | **5,580 tok/s** | 5,079 tok/s | 4,654 tok/s | 97.0 tok/s |
| 11. **+ Long-context Decode QSA Tensor Core + full-SM parallel select (retested)** | **5,537 tok/s** | **5,549 tok/s** | **5,074 tok/s** | **4,663 tok/s** | **146.1–158.3 tok/s** |

---

## Final Summary

After full retesting, **TP2 NVLink (`IQ4_NL`)** delivers consistently top-tier performance from 0 to 800K:
- **Prefill**: 32K **5,537 tok/s (5.62 s)** / 200K **5,549 tok/s (35.08 s)** / 500K **5,074 tok/s (95.90 s)** / 800K **4,663 tok/s (166.95 s)**;
- **Decode**: Short chat **186.4–237.0 tok/s (TTFT 0.42 s)** / 32K **180.1 tok/s** / 200K **171.6 tok/s** / 500K **159.1 tok/s** / 800K **146.1–158.3 tok/s**;
- For daily use, simply run `strata_qwen4-tp2-nvlink.sh` (defaults to `IQ4_NL` + `rt-lr288-v2` + `1M ctx` + `Vision` + `MTP spec=2`).

---

## System Prerequisites: Enabling `turing_unlock.targets=all` and `iommu=pt`

Peak compute throughput and NVLink direct P2P rely on two host kernel-level settings:

### 1. Unlock Full-Speed FP16 Tensor Cores on RTX 2080 Ti ([nlzy/turing-unlock](https://github.com/nlzy/turing-unlock))

Consumer Turing (TU102) caps FP16 Tensor Core (FP32 accumulate) throughput by default. Installing and enabling the `turing-unlock` kernel module restores full FP16 Tensor Core speed (official cuBLAS `M=N=K=2048` benchmark rises from `55.7` to `91.4 TFLOPS`; **note: power draw under heavy load increases significantly—evaluate cooling and PSU headroom at your own risk**).

**Install the module (Debian/Ubuntu example, requires kernel headers and build toolchain):**

```bash
git clone https://github.com/nlzy/turing-unlock.git
cd turing-unlock
make install   # automatically detects distro, builds and installs DKMS package & firmware into initramfs
```

*(Does nothing by default unless explicitly targeted in the kernel command line; you can also target specific cards by `lspci -D` PCI address, e.g. `turing_unlock.targets=0000:21:00.0,0000:22:00.0`.)*

### 2. Enable `iommu=pt` (Required for TP2 NVLink P2P)

`strata-split-2` NVLink P2P direct writes verify that every GPU's IOMMU group is in `identity` (passthrough) mode. If the kernel defaults to `DMA-FQ` translation, P2P cannot be enabled and cross-GPU transfers fall back to slow host-memory relay (~6 GB/s) or trigger DMAR write faults.

### 3. Add Both Options to GRUB Kernel Command Line (Ubuntu / Debian)

```bash
sudo nano /etc/default/grub
```

Add `turing_unlock.targets=all` and `iommu=pt` to `GRUB_CMDLINE_LINUX_DEFAULT` (on Intel platforms where IOMMU is off by default or requires explicit enablement, you can use `intel_iommu=on iommu=pt`):

```ini
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash turing_unlock.targets=all iommu=pt"
```

Update GRUB and reboot:

```bash
sudo update-grub
sudo reboot
```

*(If `turing_unlock` exits with an error during boot, perform a full power-off cycle to release its reserved DMA buffers before retrying.)*

### 4. Verify After Reboot

```bash
# 1) Confirm both parameters are present in the kernel command line
cat /proc/cmdline

# 2) Confirm turing_unlock successfully unlocked FP16 Tensor Cores
journalctl -k -b | grep turing_unlock

# 3) Confirm all GPU IOMMU groups are in identity mode (not DMA-FQ)
cat /sys/kernel/iommu_groups/*/type | sort | uniq -c
```

Both settings are active when all IOMMU groups show `identity`, `journalctl` confirms `turing_unlock` succeeded, and engine startup logs print `NVLink/CUDA P2P enabled between 2 cards`.

---

## Model Download & Format Reproduction (`UD-IQ4_NL` + Latest `MTP v2` + `Q8_0` PLE)

### 1. Model & File Sources

- **Main Model (`UD-IQ4_NL`), Latest `MTP`, and Vision Encoder (`mmproj`)**: [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main) (use `HF_ENDPOINT=https://hf-mirror.com` for mainland China mirror)
  - Trunk shard: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` (21.6 GB)
  - Latest MTP (Dec 7+ release): `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB)
  - Vision encoder: `mmproj-F16.gguf` (899 MB)
  - Alternative n-gram table: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` (or `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`, `IQ4_NL` precision)
- **`Q8_0` Precision n-gram Table (PLE)**: Sourced from Unsloth `Q8_0` shard 2 or the standalone `Qwen4-35B-A3B-PLE-Q8_0.gguf` (21 GB) provided by Strata.

### 2. Example Download Command

```bash
export HF_ENDPOINT=https://hf-mirror.com   # omit if connecting directly to Hugging Face

hf download unsloth/Qwen4-35B-A3B-GGUF \
    UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    mmproj-F16.gguf \
    --local-dir ./qwen4-src
```

### 3. One-Command Conversion & Reproduction

```bash
cd /path/to/Strata
OUT="/path/to/models/Qwen4-35B-A3B"

# 1) Main model + Q8_0 PLE -> split-native-iq4nl-q8ple.gguf
#    Drops blk.40.*, splits merged tensors, pads HC to LR=288, requantizes down_exps to Q4_0, merges PLE
python3 terminal/tools/qwen4_split_native.py \
    --gguf ./qwen4-src/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
    --out "$OUT/split-native-iq4nl-q8ple.gguf"

# 2) Latest official MTP -> mtp-bf16/rt-lr288-v2
#    Extracts tensors via mtp_qwen4_rt.py (no +1 norm offset), pads HC to LR=288, converts experts-q4_0.bin
python3 terminal/tools/qwen4_mtp_lr288.py \
    --gguf ./qwen4-src/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out "$OUT/mtp-bf16/rt-lr288-v2" \
    --vocab "$OUT/mtp-bf16/rt-lr288-v2/draft_vocab.bin"
```

- Conversion scripts: `terminal/tools/qwen4_split_native.py`, `terminal/tools/qwen4_mtp_lr288.py`, `terminal/tools/mtp_qwen4_rt.py`, `terminal/tools/qwen4_split_gguf.py`.
- Passing `UD-IQ4_NL-00002` or `engram-IQ4_NL` as `--ple-gguf` also works cleanly (the script only warns that the precision is not `Q8_0`).
- If `draft_vocab.bin` is missing when rebuilding from scratch, generate it from the source GGUF tokenizer first using `terminal/tools/draft_vocab.py` and pass it to `--vocab`.

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

We recommend **ISTA-DASLab first**, then **Unsloth** and other providers, where a compatible model fits.

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4-Flash</b></summary>

| Pack | Your RAM | Graphics card |
| --- | --- | --- |
| **SQ-64** | 64 GiB | 8, 12 or 16 GiB |
| **SQ-96** | 96 GiB | 8 or 12 GiB |
| **SQ-128** | 128 GiB | 8 or 12 GiB |

The number in the name is the RAM the pack is made for.

[Hy4-Flash packs on Hugging Face](https://huggingface.co/strata-engine/Hy4-Flash-Strata)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

[Model guide and compatibility](docs/QWEN36.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Ornith-1.5-35B-A3B</b></summary>

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

[Sizes and setup](docs/MODELS.md#ornith-15-35b-a3b).

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

</details>

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

<sub>Files: `Strata-0.2.23-windows-x64-setup.exe` · `Strata-0.2.23-linux-x86_64.AppImage` · `Strata-0.2.23-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **AMD Radeon RX 7700 / 7800 / 7900, RX 9060 / 9070, AI PRO R9700** | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6800 / 6900 · experimental** | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **Intel Arc · Linux** | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** | [Mac setup](docs/MAC.md) |
| **AMD Ryzen AI Max · Strix Halo** | [Strix Halo setup](docs/STRIX_HALO.md) |
| **NVIDIA DGX Spark · Linux** | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Sponsors of Strata

<!-- Sponsor logos: one centred row with room for five, each 130 px wide. Add the next sponsor after Olares, with &nbsp;&nbsp;&nbsp;&nbsp; between two logos. -->
<p align="center">
  <a href="https://heylinger.com"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/linger-logo-white.svg"><img src="docs/media/sponsors/linger-logo-color.svg" alt="Linger" title="Linger" width="130" align="middle"></picture></a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.olares.com/one"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/sponsors/olares-logo-white.svg"><img src="docs/media/sponsors/olares-logo-color.svg" alt="Olares" title="Olares" width="130" align="middle"></picture></a>
</p>

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/bisonbet"><img src="https://images.weserv.nl/?url=github.com/bisonbet.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="bisonbet" title="bisonbet"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

