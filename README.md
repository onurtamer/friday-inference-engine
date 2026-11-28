<div align="center">
  
# 🚀 FRIDAY Engine 2.0 (V32)
### **Bare-Metal C++17 & Native CUDA LLM Inference Engine**
*Elastic Tiered Memory • Zero External Runtime Dependencies • Real-Time Token Streaming*

[![C++17](https://img.shields.io/badge/C++-17-00599C.svg?style=for-the-badge&logo=c%2B%2B)](https://en.wikipedia.org/wiki/C%2B%2B17)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900.svg?style=for-the-badge&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Platform](https://img.shields.io/badge/Platform-Windows%20Native-0078D6.svg?style=for-the-badge&logo=windows)](https://microsoft.com)
[![Models](https://img.shields.io/badge/Models-Qwen2.5--32B%20%7C%20Llama%203.1%208B%20%7C%20Qwen3%208B-8A2BE2.svg?style=for-the-badge)](#step-2-download-a-model)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Experimental-orange.svg?style=for-the-badge)](docs/ROADMAP.md)

<p align="center">
  <b>Run Qwen2.5-32B, Llama 3.1 8B and Qwen3 8B locally on a 12 GB consumer GPU, with the layers that do not fit computed on the CPU.</b><br>
  No PyTorch. No ONNX Runtime. No llama.cpp. No vLLM. Plain C++17 and CUDA (plus the header-only nlohmann/json).
</p>

</div>

---

## 📖 Overview

**FRIDAY Engine 2.0** is an experimental inference engine written from scratch in **C++17** and **NVIDIA CUDA**.

> **Project status:** experimental. The v1 plan (CUDA + ARM64 CPU backends, GGUF loading, chat, persistent memory, OpenAI-compatible API) is in [docs/ROADMAP.md](docs/ROADMAP.md); decisions are recorded in [docs/decisions/](docs/decisions/).

Modern cloud and edge LLM deployments are heavily constrained by high memory demands and runtime overhead. The tested **32-billion-parameter** model (`Qwen2.5-32B-Instruct` Q2_K) is a 12.3 GB file, more than a 12 GB GPU can hold next to its KV cache.

FRIDAY Engine splits a model between the GPU and the CPU (**Elastic Tiered Memory**): as many transformer layers as fit are kept in VRAM and computed with custom CUDA kernels; the remaining layers stay in host RAM and are computed on the CPU with SIMD kernels, so no weights cross PCIe during generation. On an RTX 3060 12 GB + Ryzen 5 5600X it decoded Qwen2.5-32B-Instruct Q2_K at 10.2 tok/s and the 8B models at 51.4-52.2 tok/s (2026-11-15): 73% and 93-94% of llama.cpp b12189 at its best settings; see [Benchmarks](#-benchmarks). How decode got there, step by step with measurements: [docs/writeups/decode-rtx3060.md](docs/writeups/decode-rtx3060.md).

---

## ⚡ Key Innovations & Architectural Breakthroughs

```mermaid
flowchart TD
    subgraph Storage["1. Storage & Preprocessing"]
        GGUF["model.gguf (e.g. Qwen2.5-32B-Instruct-Q2_K)"] -->|GGUF reader| META["hyper-parameters + tokenizer + tensor table"]
    end

    subgraph Initialization["2. Elastic Tiered Memory Initialization"]
        META --> ETM["Elastic Tiered Memory Manager"]
        ETM -->|Static Tensors| EMB["output.weight + output_norm (GPU), token_embd (host RAM)"]
        ETM -->|VRAM budget incl. KV cache| GPU_LAYERS["GPU layers 0 .. N-1 + their KV cache"]
        ETM -->|Rest| HOST_LAYERS["CPU layers N .. L-1 in host RAM + their KV cache"]
    end

    subgraph Inference["3. Per-token decode"]
        direction TB
        GPU_LAYERS --> GPU_PHASE["GPU: RMSNorm, dp4a K-quant GEMV, RoPE, GQA attention, SwiGLU"]
        GPU_PHASE -->|hidden state, 10 KB| CPU_PHASE["CPU: AVX2 K-quant GEMV + the same ops, thread pool"]
        HOST_LAYERS --> CPU_PHASE
        CPU_PHASE -->|hidden state, 10 KB| HEAD["GPU: final norm + LM head"]
        HEAD --> STREAM["BPE UTF-8 Tokenizer -> Console Stream"]
    end
```

### 1. 🧠 Elastic Tiered Memory (ETM) Architecture
- **Dynamic VRAM Sizing (`--vram <gb>`):** The engine probes total and available physical VRAM dynamically (or obeys a user-specified limit such as `--vram 6.0`).
- **GPU layers first:** the LM head and output norm stay in VRAM; then as many transformer layers as fit, each charged with its share of the GPU KV cache (`--ctx`). The embedding table lives in host RAM (one row is uploaded per token).
- **Backends:** `friday::Engine` (engine.h) is the only API the CLI and tests use; it hides device memory. The CUDA backend (`Transformer`) runs the GPU layers and hands the rest to the CPU backend (`CpuLayerRunner`), which can also run a whole model, embedding and LM head included, when there is no GPU or with `--backend cpu`.
- **CPU layers:** the remaining layers are loaded into host RAM at startup and computed on the CPU (`--threads`, default 2/3 of the logical CPUs). Only the 10 KB hidden state crosses PCIe, twice per token. No disk I/O occurs during generation.
- **Why not stream weights over PCIe?** Measured on the dev box: PCIe 3.0 x16 moves ~13 GB/s, the CPU reads host RAM at ~38 GB/s, so computing a non-resident layer on the CPU (~6 ms) beats copying it to the GPU every token (~13 ms). The previous streaming mode (DMA slots, two CUDA streams) is still available with `FRIDAY_OFFLOAD=stream`.

### 2. ⚡ Native Custom CUDA GEMV Kernels
FRIDAY does not link against external BLAS or inference libraries. Every operation is hand-written:
- **K-quant GEMV with int8 activations (`Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`):** the activation is quantized to int8 in blocks of 32 (as in llama.cpp's mmvq path) and weights are multiplied with `__dp4a`; 80–90% of the RTX 3060's memory bandwidth on the large matrices. `FRIDAY_GEMV_FP32=1` selects the older fp32-activation kernels.
- **CPU K-quant GEMV (AVX2/FMA/F16C):** same int8 activation format, `maddubs`-based dot products, runtime CPU check with a scalar fallback; ~34 GB/s on a Ryzen 5 5600X.
- **`Q6_K` GEMV Kernel:** warp-per-row, coalesced (LM head).
- **`Q4_0` / `Q4_1` / `Q8_0` GEMV Kernels:** legacy formats.
- **Fast RMSNorm:** Vectorized FP32/FP16 normalization with warp-shuffle reduction.
- **Custom RoPE (Rotary Position Embeddings):** Direct device rotation supporting rotary base frequencies up to $1,000,000$ (as required by modern Qwen2.5 models).
- **SwiGLU Non-Linearity:** Parallel fused kernel computing `silu(gate) * up` in place.

### 3. 🛡️ Numerically Stable FP32-Safe Softmax
> Decode attention runs where its layer runs: a CUDA kernel over the fp16 GPU KV cache for GPU layers, and a multithreaded CPU implementation (same math and fp16 rounding points) for CPU layers.

Under Grouped-Query Attention (GQA) with scaling factors ($1 / \sqrt{d_k}$), standard FP16 softmax accumulators often experience exponent overflow or catastrophic cancellation, producing `NaN` or infinite values.
FRIDAY Engine implements a **two-pass online Safe Softmax**:
1. Finds the maximum attention score per head across sequence positions.
2. Subtracts the maximum before exponentiation and computes intermediate exponentials and sum in **FP32 registers**, safely casting back to `half` for final score-value projection.

### 4. 🔤 Native Fast C++ BPE Tokenizer
- Clean, standalone C++ implementation of Byte Pair Encoding (BPE).
- Full UTF-8 byte-to-unicode remapping (decoding GPT-2 / Qwen artifacts like `Ġ` $\to$ space, `Ċ` $\to$ newline, `ĉ` $\to$ tab, `\xe2\x96\x81`).
- Native ChatML support (`<|im_start|>system...<|im_end|><|im_start|>user...<|im_end|><|im_start|>assistant`).
- **Real-Time Token Streaming:** Tokens appear immediately on the console (`std::flush`) with negligible latency as they are decoded.

### 5. 📦 Direct GGUF Loading
The engine reads `.gguf` files directly: hyper-parameters and the tokenizer come from the GGUF metadata, and each layer's tensors are read into one packed buffer (GGUF does not guarantee that a layer's tensors are contiguous). The C++ reader is bounds-checked and rejects truncated or malformed files. The older `converter.py` workflow (4 KB-aligned `friday_aligned_int4.bin` + `tensor_map.json` + `model_params.json` + `tokenizer_config.json`) still works but is **deprecated** and will be removed in a later release.

---

## 🏗️ Repository Structure

```
friday-inference-engine/
├── CMakeLists.txt              # CMake build (MSVC + NVCC; -DFRIDAY_ENABLE_CUDA=OFF for a CPU-only build)
├── main.cpp                    # CLI entry point: options, model registry commands, streaming loop
├── engine.h/.cpp               # friday::Engine, the public API (step, prefill, host logits)
├── transformer.h/.cpp          # CUDA backend: residency planner, fused GPU layers, CUDA Graph, prefill
├── model_layout.h/.cpp         # Tensor table and packed per-layer buffers, shared by both backends
├── model_config.h/.cpp         # Hyper-parameters from GGUF metadata
├── gguf_file.h/.cpp            # Bounds-checked GGUF reader (metadata + tensor table)
├── model_registry.h/.cpp       # Local model registry (models list/add/remove/verify)
├── sha256.h/.cpp               # Self-contained SHA-256 for the registry
├── hpc_k_quants.h/.cu          # Int8-activation dp4a GEMV (Q2_K..Q6_K, Q8_0) and its norm/quantize producers
├── attention_kernels.h/.cu     # Decode attention (GQA split-K, fp16/int8 KV) and causal prefill attention
├── prefill_kernels.h/.cu       # Batched prefill: int8 tensor-core GEMM (one-pass and two-pass)
├── cuda_math_kernels.h/.cu     # RMSNorm, RoPE + KV store, residual/bias, legacy Q4_0/Q4_1/Q8_0 GEMV
├── int4_kernel.cu              # INT4 GEMV kernel
├── kernel_dispatcher.h/.cpp    # Runtime GEMV kernel selector
├── cpu_backend.h/.cpp          # CPU backend: CPU-computed layers and the CPU-only engine
├── cpu_kquants.h/.cpp          # AVX2/FMA/F16C K-quant GEMV (same int8 activations), scalar fallback
├── cpu_ops.h/.cpp              # CPU norm, RoPE and attention with the GPU's fp16 rounding points
├── cpu_threadpool.h/.cpp       # Persistent thread pool for the CPU layers
├── io_manager.h/.cpp           # Model file I/O
├── memory_manager.h/.cpp       # Pinned host memory & device buffer management
├── gpu_monitor.h/.cpp          # NVML loaded at run time (clocks, temperature, power, PCIe link)
├── system_info.h/.cpp          # CPU features, RAM, system CPU load
├── tokenizer.h/.cpp            # Byte-level BPE tokenizer (qwen2 / llama-bpe pre-tokenizers)
├── unicode_tables.h            # Generated Unicode tables for the pre-tokenizer
├── friday_types.h              # Platform I/O types and alignment constants
├── converter.py                # Deprecated: GGUF -> 4KB aligned .bin + tensor_map.json
├── include/
│   └── nlohmann/
│       └── json.hpp            # Header-only JSON library
├── tests/
│   ├── unit/                   # GGUF reader, model registry, tokenizer (CPU only)
│   ├── kernels/                # GPU and CPU kernels vs. gguf reference, prefill GEMM and attention
│   ├── model/                  # Golden tests vs. llama.cpp, prefill vs. step, tokenizer ids
│   └── tokenizer/              # Reference token ids and their generators
├── tools/
│   ├── bench/                  # friday-bench, llama.cpp comparison script, decode estimate model
│   └── *.py                    # GGUF tokenizer export, Unicode table generator
├── docs/
│   ├── ROADMAP.md              # Milestones and version scope
│   ├── BENCHMARKS.md           # Benchmark method and measured results
│   ├── bench/                  # Raw benchmark JSON, one directory per session
│   ├── writeups/               # Performance write-ups
│   └── decisions/              # Architecture decision records (ADRs)
├── experimental/               # Prototype runtime, cognition and tests; not built (see its README)
├── .gitignore                  # Strict ignore rules for large weights and build artifacts
├── LICENSE                     # Apache License 2.0
└── README.md                   # Technical documentation
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Operating System:** Windows 10 / 11 (Linux builds are not yet tested)
- **Compiler:** Microsoft Visual Studio 2022 (MSVC C++17)
- **CUDA Toolkit:** NVIDIA CUDA Toolkit 12.0 or higher
- **Build System:** CMake 3.18 or higher
- **GPU:** NVIDIA GPU. The build targets `sm_86` (RTX 30-series) by default; other architectures need `CMAKE_CUDA_ARCHITECTURES` changed and are untested.

### Step 1: Clone the Repository
```bash
git clone https://github.com/onurtamer/friday-inference-engine.git
cd friday-inference-engine
```

### Step 2: Download a Model
Download a GGUF file of a supported model. No conversion step is needed.

| Architecture | Tested model (golden test vs. llama.cpp) | Weight types (GPU and CPU kernels) |
| :--- | :--- | :--- |
| `qwen2` (Qwen2.5) | Qwen2.5-32B-Instruct Q2_K | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 |
| `llama` (Llama 3.x) | Meta-Llama-3.1-8B-Instruct Q4_K_M | (same) |
| `qwen3` (Qwen3) | Qwen3-8B Q4_K_M | (same) |

Requirements today: head dimension 128, BPE (`gpt2`) tokenizer with the `qwen2` or `llama-bpe` pre-tokenizer. Other architectures are rejected with a message. Mistral (SentencePiece tokenizer) is planned after roadmap R3.

### Step 3: Build the Engine
Build the project in `Release` mode using CMake:
```bash
cmake -B build -A x64
cmake --build build --config Release
```
*The compiled binary will be located at `build/Release/FridayEngine.exe`.*

CPU-only build (no CUDA toolkit needed; runs the whole model on the CPU):
```bash
cmake -B build-cpu -A x64 -DFRIDAY_ENABLE_CUDA=OFF
cmake --build build-cpu --config Release
```
`FridayEngine --info` prints what the machine offers (CPU features, RAM, CUDA devices with VRAM and PCIe link) and which backend will be used.

### Step 4: Run Inference
Launch the engine with your preferred VRAM allocation:
```bash
# Auto-detect available VRAM:
.\build\Release\FridayEngine.exe Qwen2.5-32B-Instruct-Q2_K.gguf

# Or cap the VRAM budget (e.g., 6.0 GB):
.\build\Release\FridayEngine.exe --vram 6.0 Qwen2.5-32B-Instruct-Q2_K.gguf
```

### Step 5: Run the Tests
```bash
cmake -B build -A x64 -DFRIDAY_MODEL_DIR=<dir with Qwen2.5-32B-Instruct-Q2_K.gguf>
cmake --build build --config Release
ctest --test-dir build -C Release -L unit    # CPU only, < 10 s
ctest --test-dir build -C Release -L gpu     # GPU kernels vs. gguf reference (needs Python gguf + numpy)
ctest --test-dir build -C Release -L model   # end-to-end regression snapshot, ~1 min
```
Tests labelled `known-failing` document open defects and are expected to fail until fixed. The `model` label also includes CPU-only tokenizer tests against reference Qwen2 token ids (tokenizer read from the GGUF). Tests for the deprecated `.bin` path run only if `friday_aligned_int4.bin`, `tensor_map.json` and `tokenizer_config.json` are also present.

---

## ⚙️ Command-Line Interface (CLI)

| Option | Argument | Description | Default |
| :--- | :--- | :--- | :--- |
| `--vram` | `<float>` | Maximum GPU VRAM to allocate for weights and buffers (in GB). | `0.0` (Auto-detect free VRAM) |
| `--ctx` | `<int>` | KV cache capacity in tokens (prompt + generated). GPU layers keep it in VRAM (fp16, 4 KiB per token per layer for Qwen2.5-32B), CPU layers in host RAM. | `2048` |
| `--threads` | `<int>` | CPU threads for the CPU-computed layers. | `0` (2/3 of the logical CPUs) |
| `--backend` | `auto` / `cuda` / `cpu` | `cpu` runs every layer, the embedding and the LM head on the CPU. `FRIDAY_BACKEND` sets the same for tools such as the golden test. | `auto` (CUDA if a device is present) |
| `--kv` | `auto` / `f16` / `q8` | GPU KV cache format. `q8` (int8 + fp16 scale per 32 values) halves its VRAM, which can fit more layers on the GPU, and changes numerics slightly. `auto` uses `f16` when the whole model fits on the GPU with it, otherwise `q8` if that fits more layers. `FRIDAY_KV` sets the same. | `auto` |
| `--info` | | Capability report, then exit. | |

| `<model_path>`| `<string>` | Path to the `.gguf` model file, or the id of a registered model (a converted `.bin` is still accepted, deprecated). | `friday_aligned_int4.bin` |

A/B switches for development (environment variables): `FRIDAY_FUSED=0` (unfused GPU layer kernels), `FRIDAY_GRAPH=0` (no CUDA Graph), `FRIDAY_ATTN_SPLIT=0` (single-block attention), `FRIDAY_GEMV_FP32=1` (fp32-activation GEMV), `FRIDAY_OFFLOAD=stream` (stream non-resident layers over PCIe).

### Model registry
```bash
FridayEngine models add Qwen2.5-32B-Instruct-Q2_K.gguf qwen2.5-32b-q2k   # hashes the file once (~40 s for 12 GB)
FridayEngine models list                                                 # id, architecture, quant, size, parameters, license, SHA-256
FridayEngine models verify qwen2.5-32b-q2k                               # re-hash and compare
FridayEngine models remove qwen2.5-32b-q2k                               # forgets the entry, keeps the file
FridayEngine qwen2.5-32b-q2k                                             # run by id
```
The registry is a JSON file: `%APPDATA%\friday\models.json` on Windows, `~/.config/friday/models.json` on Linux (override with `FRIDAY_REGISTRY`). The license is taken from the GGUF `general.license` field when present; check the model card in any case.

---

## 📊 Benchmarks

Measured by the author on one machine: **RTX 3060 12 GB (PCIe 3.0 x16), Ryzen 5 5600X, 16 GB DDR4, Windows 11**. How decode was optimized, with the measurements behind each step: [docs/writeups/decode-rtx3060.md](docs/writeups/decode-rtx3060.md).

Measured 2026-11-15 with `friday-bench` and `tools/bench/llama_cpp_bench.py` (same session, same prompt tokens, greedy, 512-token prompt + 128 generated, median of 5 runs; llama.cpp at its fastest `-ngl` for the model; conditions in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#follow-up-2026-11-15-two-pass-prefill-gemm)):

| Model | FRIDAY decode | llama.cpp b12189 decode | FRIDAY prefill | llama.cpp prefill |
| :--- | ---: | ---: | ---: | ---: |
| Meta-Llama-3.1-8B-Instruct Q4_K_M (all on GPU) | 52.2 tok/s | 55.9 tok/s | 1248 tok/s | 1947 tok/s |
| Qwen3-8B Q4_K_M (all on GPU) | 51.4 tok/s | 54.7 tok/s | 1209 tok/s | 1861 tok/s |
| Qwen2.5-32B-Instruct Q2_K (GPU + CPU) | 10.2 tok/s (56/64 on GPU) | 13.9 tok/s (`-ngl 60`) | 294 tok/s | 350 tok/s (`-ngl 58`) |

**llama.cpp is currently faster on this machine**: FRIDAY decode is 93-94% of llama.cpp on the 8B models and 73% on the 32B model (FRIDAY keeps fewer of its layers on the GPU to leave room for the batched prefill), and prefill is 64-65% and 84%. Earlier README figures that showed FRIDAY ahead on the 32B model compared against llama.cpp at `-ngl 50`, which is well below its best setting here; they were wrong and are withdrawn. Raw results: [docs/bench/2026-11-15-rtx3060](docs/bench/2026-11-15-rtx3060) (earlier: [2026-11-09](docs/bench/2026-11-09-rtx3060)).

Method, tools (`friday-bench`, llama.cpp comparison script) and estimates for other hardware: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

- Outputs are checked against llama.cpp on every change: 32/32 identical greedy tokens, top-1 log-prob difference below 0.3 at every step (latest recorded maxima: 0.24 Qwen2.5-32B, 0.050 Llama 3.1 8B, 0.022 Qwen3 8B; `ctest -L model`).

---

## 🎯 Design Philosophy

> *"High-performance systems programming is not about adding more abstractions; it is about eliminating unnecessary ones until only compute and memory remain."*

FRIDAY Engine explores how far 8B and 32B models can be pushed on modest consumer hardware (a 12 GB GPU and a desktop CPU) when framework overhead is removed.

---

## 📄 License
This project is licensed under the [Apache License 2.0](LICENSE).

## 🙏 Acknowledgements
AI-assisted tooling was used during development.

