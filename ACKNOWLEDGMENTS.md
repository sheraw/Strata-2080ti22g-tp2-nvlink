# 鸣谢（Acknowledgments）

本仓库是 **Strata 引擎在 2 × RTX 2080 Ti 22 GB（sm_75）+ NVLink 双卡上的 TP2（真张量并行）部署 fork**。
它能跑起来，站在一整条开源工作链上。按依赖层次真诚鸣谢每一位作者与贡献者：

## 一、代码主线（引擎本体）

| 项目 | 作者 / 组织 | 许可证 | 在本包中的角色 |
|---|---|---|---|
| **Strata** | [Niko1221](https://github.com/Niko1221) 及 Strata contributors | MIT | 最上游引擎与 Terminal / 文档 / 工具链。`SRC/LICENSE` 保留其版权声明（Copyright (c) 2026 Niko1221 and the Strata contributors） |
| **sFNX**（split-every-layer 引擎） | [John Fink](https://github.com/johnfink8/sfnx)（commit `f9ba1e9`） | MIT | `SRC/engine/src/split/` 的直接来源：逐层切分（专家按 FF 宽度、attention K/V 按位置、输出头按词表）的 TP 设计与引擎进程。声明见 `SRC/engine/third_party/sfnx/NOTICE.md` |
| **Strata-2080ti22g-tp2**（fork） | [hicaonmb](https://github.com/hicaonmb/Strata-2080ti22g-tp2) | MIT（随上游） | 本包的**直接上游**：QSA Tensor Core decode 重构 + P2P ring（ring_ce/hg_in/rg_in/arecv 全驻 VRAM、prompt P2P push），使 TP2 首次在消费级双 22G 卡上稳定运行。本包在它之上的增量全部列于 `FORK.md` 与 `patches/` |

## 二、随源码保留的第三方库（`SRC/engine/third_party/`，各自带 LICENSE / NOTICE / UPSTREAM 声明）

| 项目 | 作者 | 许可证 | 用途 |
|---|---|---|---|
| **llama.cpp / ggml** | [Georgi Gerganov](https://github.com/ggml-org/llama.cpp) 及 ggml authors（pin `3cf0325`） | MIT | GGUF 格式与工具链：`third_party/ggml`、`strata-ggml`、`strata-gguf-py`、`strata-llama` |
| **stb_image** v2.30 | Sean Barrett（经 llama.cpp vendor） | MIT / Public domain | 视觉塔图像解码（`third_party/stb/UPSTREAM.md`） |
| **Zstandard** | Yann Collet / Facebook | BSD | `third_party/zstd-dec`（解压） |
| **gufo** | gufo contributors（https://github.com/gufo-org/gufo） | MIT | gfx11 routed-expert GEMM 内核（AMD 路径，`third_party/gufo/NOTICE.md`） |
| **libstrix** | asf0（https://github.com/asf0/libstrix） | MIT | workgroup barrier 思路（AMD 路径，`third_party/libstrix/NOTICE.md`） |
| **jsonhpp** | 见 `SRC/engine/third_party/strata-llama/licenses/LICENSE-jsonhpp` | MIT | JSON 解析（随 strata-llama） |

## 三、模型与权重资产（不含在本包内，运行时使用）

| 项目 | 作者 | 许可证 | 说明 |
|---|---|---|---|
| **Qwen4-35B-A3B** | 阿里巴巴 Qwen 团队 | Apache-2.0 | 主干模型；声明存于 `SRC/notices/QWEN4-35B-A3B-APACHE-2.0.txt` |
| **UD-IQ4_NL / UD-Q4_K_XL GGUF 量化** | Unsloth（ModelScope / Hugging Face） | 随模型 | 本包实测所用量化档 |
| **DFLASH2** | tjm8874 | MIT | 草稿机制之一；声明存于 `SRC/notices/DFLASH2-TJM8874-MIT.txt` |
| **INKLING-2-MINI-DFLASH2** | 见 notice 文件 | Apache-2.0 | 声明存于 `SRC/notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt` |

## 四、系统与工具链依赖

- **NVIDIA 驱动（R580 系）/ CUDA 12.9**（sm_75；CUDA 13 已弃 Volta 架构，勿升）
- **turing_unlock** 内核模块 —— 22 GB 魔改卡解锁 FP16 Tensor Core（GFW boot complete）
- **NVLink 桥**（Link0 25.781 GB/s，实测 cudaMemcpyPeer 24.2 GB/s、0 字节损坏）
- cmake / g++（C++20）/ CUDA toolkit；python3 + jinja2 / regex / pyyaml / numpy / tqdm / gguf

## 五、许可证合规说明

- 上游 Strata 与 sFNX 均为 **MIT**：版权与许可声明随 `SRC/LICENSE`、`SRC/engine/third_party/sfnx/LICENSE` 原样保留。
- 各 vendored 库的 LICENSE / NOTICE / UPSTREAM 文件均在其目录内原样保留（MIT/BSD 均要求随分发保留声明）。
- 模型权重（Apache-2.0）不在本包内；引用其名称不代表对模型本身的再分发。
- 本 fork 对上游的**全部修改**以补丁形式列于 `patches/`（可直接 `patch -p1` 回放到干净的 fork 检出上），便于与上游对账合并。

> 如果本包对你有用，请给上游项目点赞：Niko1221/Strata、johnfink8/sfnx、hicaonmb/Strata-2080ti22g-tp2、ggml-org/llama.cpp。