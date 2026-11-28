# Taking Qwen2.5-32B decode from 1.5 to 10.2 tok/s on an RTX 3060

FRIDAY is a C++17/CUDA inference engine written from scratch. On 2026-11-07 it
decoded Qwen2.5-32B-Instruct Q2_K at 1.5-1.6 tok/s on an RTX 3060 12 GB
(`docs/ROADMAP.md`). On 2026-11-15 it decoded the same model at 10.19 tok/s,
against 13.94 tok/s for llama.cpp b12189 at its best setting in the same
session: 73% (`docs/bench/2026-11-15-rtx3060/`). On the 8B models that fit in
VRAM, FRIDAY reached 93-94% of llama.cpp. llama.cpp is still faster on every
model measured. Every number below names its source: a file in this repository
or a commit.

Sources: [ROADMAP](../ROADMAP.md), [BENCHMARKS](../BENCHMARKS.md), raw results
in [docs/bench](../bench/), [estimate.py](../../tools/bench/estimate.py) and
[hardware.json](../../tools/bench/hardware.json). Commit hashes refer to this
repository's history.

## Setup

| Item | Value | Source |
| :--- | :--- | :--- |
| GPU | NVIDIA GeForce RTX 3060, 12 GB (12,884,901,888 bytes), build target sm_86 | bench JSON `system.gpu`; `CMakeLists.txt` |
| GPU memory bandwidth | 360 GB/s (spec sheet) | `tools/bench/hardware.json` |
| PCIe link | 3.0 x16; ~13 GB/s measured | bench JSON `pcie_gen_max`/`pcie_width_max`; commit 69477a5 |
| Driver | 610.74 (2026-11-09), 610.88 (2026-11-15) | bench JSON `system.gpu.driver` |
| CPU | AMD Ryzen 5 5600X, 12 logical CPUs, AVX2/FMA/F16C | bench JSON `system` |
| RAM | 16 GB DDR4-3200 dual channel (51.2 GB/s spec); host RAM read ~38 GB/s measured | `docs/BENCHMARKS.md`; `hardware.json`; commit 69477a5 |
| OS, toolchain | Windows 11; VS 2022, CUDA 12.6 | `docs/BENCHMARKS.md`; commits 9e6a967, 3040b3e |
| Models | Qwen2.5-32B-Instruct Q2_K (64 layers, 12,313,099,136 bytes); Meta-Llama-3.1-8B-Instruct Q4_K_M (32 layers, 4,920,739,232 bytes); Qwen3-8B Q4_K_M (36 layers, 5,027,783,488 bytes) | bench JSON `model` |
| Reference | llama.cpp b12189-80d2c0c2c, `llama-server` | bench JSON `build` |

The Qwen2.5-32B file (11.47 GiB) does not fit in VRAM next to the KV cache, so
every 32B configuration below splits its layers.

## The ceiling

Single-stream decode reads every weight once per token, so it is bound by
memory bandwidth, not compute:

```math
\text{tok/s} \le \frac{BW}{\text{bytes read per token}}
```

The first target (`docs/ROADMAP.md`, priority P1) was computed for the design of
that time: resident layers read from VRAM, the other layers copied over PCIe
every token.

```math
t_\text{token} \ge \frac{B_\text{resident}}{BW_\text{VRAM}} + \frac{B_\text{streamed}}{BW_\text{PCIe}}
```

With 55 of 64 layers resident this gave a ceiling of ~10 tok/s, against a
measured 1.5-1.6 tok/s. The goal was at least 60% of the ceiling.

That ceiling turned out to be a property of the design, not of the machine. Once
the non-resident layers ran on the CPU instead (see below), the second term
became host RAM bandwidth. `tools/bench/estimate.py` models that design:

```math
t_\text{token} = \frac{B_\text{gpu}}{BW_\text{gpu}\, e_\text{gpu}} + \frac{B_\text{cpu}}{BW_\text{cpu}\, e_\text{cpu}} + t_\text{fixed} + n_\text{cpu}\, t_\text{layer} + t_\text{handoff}
```

Calibrated on this machine (`tools/bench/hardware.json`): $e_\text{gpu} = 0.83$
(GEMV ~300 of 360 GB/s), $e_\text{cpu} = 0.66$ (~34 of 51.2 GB/s),
$t_\text{fixed} = 1.3$ ms, $t_\text{layer} = 0.25$ ms, $t_\text{handoff} = 6.6$
ms. For Qwen2.5-32B with fp16 KV at context 2048 it predicts 12.1 tok/s (57/7
split) against a measured 12.25 (`docs/BENCHMARKS.md`, Estimates).

## Measurement

Every step started from a per-token time breakdown and the bandwidth each
kernel reached. The main readings, in order:

| When | Reading | Source |
| :--- | :--- | :--- |
| 2026-11-08, start | Q6_K LM head 225 ms per token, ~2.7 GB/s | 9cd3e74 |
| after the LM head fix | CPU attention + copies ~190 ms, MLP GEMV ~171 ms (~16% of bandwidth), PCIe streaming ~42 ms | ROADMAP step 1 |
| GEMV kernels | fp32 activations 14-28% of VRAM bandwidth; dp4a 80-90%; Q6_K 176-205 -> ~318 GB/s; AVX2 CPU GEMV ~34 GB/s | ROADMAP 3a; 243f024; `hardware.json` |
| microbenchmark, 2026-11-08 | GPU phase 45.3 ms per token, GEMV-only floor 39 ms | ROADMAP "Evaluated next" |
| `FRIDAY_PROFILE=1`, 2026-11-10 | GPU layers 42.7 ms (58 layers, ~250 GB/s), CPU layers 36.2 ms (6 layers, ~29 GB/s), tail 2.0 ms | 5cd396a; BENCHMARKS |

## Decisions

### Q6_K LM head: thread-per-row to warp-per-row (2026-11-08)

- **Problem:** the Q6_K LM head of Qwen2.5-32B is 609 MiB, and it took 225 ms
  per token.
- **Evidence:** the kernel used one thread per output row, so adjacent threads
  read addresses 4200 bytes apart, at ~2.7 GB/s.
- **Change:** a warp-per-row kernel with coalesced loads, like the K-quant
  kernels added in 3040b3e.
- **Result:** decode went from 1.57 to 2.42 tok/s, with golden diffs unchanged.
  Later, int8 activations raised the kernel from 176-205 to ~318 GB/s
  (243f024).
- **Commits:** 9cd3e74, 243f024.

### GPU decode attention and an fp16 KV cache (2026-11-08)

- **Problem:** attention ran on the CPU, with Q/K/V copied to the host every
  layer: ~190 ms per token.
- **Change:** a single-query GQA attention kernel and an fp16 KV cache in VRAM,
  sized by `--ctx`.
- **Result:** 2.42 to 3.44 tok/s, median of 3. Kernel error against the old CPU
  math was rel L2 <= 2.1e-4.
- **Commit:** 1dace5d.

### Warp-coalesced GEMV to dp4a int8-activation K-quant GEMV (2026-11-08)

- **Problem:** the warp-per-row Q2_K/Q3_K/Q4_K kernels (3040b3e) used fp32
  activations, and the MLP GEMV took ~171 ms per token.
- **Evidence:** the kernels ran at 14-28% of VRAM bandwidth.
- **Change:** the activation was quantized to int8 in blocks of 32 values, the
  same format as llama.cpp's mmvq path, and the dot products used `__dp4a`.
- **Result:** 80-90% of VRAM bandwidth, and decode went from 3.44 to 5.36
  tok/s (ROADMAP step 3a).
- **Commit:** 69477a5.

### Compute non-resident layers on the CPU instead of streaming them (2026-11-08)

- **Problem:** layers that did not fit in VRAM were copied over PCIe every
  token.
- **Evidence:** PCIe 3.0 x16 moved ~13 GB/s, while the CPU read host RAM at
  ~38 GB/s. Computing a non-resident layer on the CPU took ~6 ms; copying it to
  the GPU took ~13 ms (`README.md`).
- **Change:** non-resident layers stayed in host RAM and ran on an AVX2/FMA
  K-quant GEMV, with the same int8 activations and fp16 rounding points as the
  GPU. Only the 10 KB hidden state crossed PCIe, twice per token.
- **Result:** 5.36 to 9.71 tok/s with a 56/8 split. Moving the embedding table
  to host RAM and using 8 threads brought it to 10.55 tok/s with a 57/7 split,
  median of 3 (ROADMAP steps 3b, 3c).
- **Commit:** 69477a5.

### Fused GPU layer and CUDA Graph (2026-11-09)

- **Problem:** the GPU phase took 45.3 ms against a GEMV-only floor of 39 ms.
- **Evidence:** each layer took ~27 kernel launches.
- **Change:**
  - RMSNorm+quantize and SiLU*up+quantize kernels, with gate and up in one GEMV
    launch.
  - Bias and residual moved into the GEMV epilogue, and RoPE and the KV write
    into one kernel: ~12 launches per layer.
  - A CUDA Graph of the resident layers; the position is read from device
    memory, so the graph replays unchanged.
- **Result:**
  - Both changes were bit-identical to before.
  - The graph alone saved 4.5 ms per token (45.3 to 40.8 ms, microbenchmark).
  - Together they took Llama 3.1 8B from 47.1 to 51.9 tok/s and Qwen3 8B from
    45.6 to 50.0.
- **Commit:** 2c743b2.

### GQA-aware split-K decode attention (2026-11-09, 2026-11-10)

- **Problem:** on 2026-11-09, FRIDAY was ~10% behind llama.cpp at 512-640
  context, but only ~2% behind at short context.
- **Evidence:** the gap grew with context length, so attention cost was the
  suspect (`docs/BENCHMARKS.md`).
- **Change:**
  - The first version split the sequence into 256-position chunks (2c743b2),
    which gained 13% at ~1500 context.
  - The second version used one block per (kv head, split) instead of per query
    head. K and V were then read once for a whole GQA group: 4 query heads for
    the 8B models, 5 for Qwen2.5-32B.
- **Result:**
  - Attention kernel time (Llama 8B shapes): 44 to 25.7 us at context 640, and
    80 to 57.6 us at context 2048.
  - Decode against llama.cpp: Llama 3.1 8B rose from 90% to 92%, and Qwen3 8B
    from 89% to 92%.
- **Commits:** 2c743b2, 8217fa4.

### Instability with full VRAM, and the 56/8 split (2026-11-10)

- **Problem:** split GPU+CPU runs varied between rounds. On 2026-11-09, three
  short-context rounds gave 9.18, 12.20 and 12.16 tok/s, while llama.cpp gave
  13.15-13.26 (`docs/bench/2026-11-09-rtx3060/alt_*.json`).
- **Evidence:**
  - With `FRIDAY_PROFILE=1`, slow runs were slow in the GPU phase: 48-112 ms
    instead of ~45 ms.
  - Slow runs happened when VRAM was nearly full: 9 of 17 runs were slow, against
    0 of 17 with ~340 MiB left free.
  - Weights or untouched allocations in that space made no difference. The
    cause inside the driver was not verified.
- **Change:** when a model is split, the planner keeps room for two layer-sized
  prefill staging buffers. They are allocated only while a batched prefill runs.
- **Result:**
  - The default Qwen2.5-32B split moved from 58/6 to 56/8, and the CPU phase
    grew from ~35 to ~49 ms.
  - 6 of 6 runs were stable at ~9.8 tok/s, against 6.3-10.5 before.
  - `FRIDAY_PREFILL_STAGE=0` restores the old split.
- **Commit:** 81f7d42.

### Batched and two-pass int8 tensor-core prefill GEMM (2026-11-10 to 2026-11-15)

- **Problem:** prefill ran one token per step. On 2026-11-09, Llama 3.1 8B did
  51 tok/s against 1944 for llama.cpp, and Qwen2.5-32B did 11.1
  (`docs/BENCHMARKS.md`).
- **Changes and results:**
  1. A batched int8 tensor-core GEMM (`mma`, compute capability 8.0+) multiplied
     dequantized weight tiles with the engine's int8 activations: Llama 3.1 8B
     went from 51 to 465 tok/s (5252386).
  2. Larger tiles, a causal attention kernel, and CPU layers run on the GPU
     through the staging buffers: 465 to 1057 tok/s; Qwen2.5-32B 18 to 197
     (beb4649).
  3. Two-pass from 288 tokens: weight rows dequantized to int8 into a scratch of
     up to 64 MiB, then a plain int8 GEMM, bit-identical. Llama 3.1 8B 1080 to
     1248 tok/s, Qwen3 8B 997 to 1209, Qwen2.5-32B 274 to 294 (b6e1073).
- **Commits:** 5252386, beb4649, b6e1073.

## Correctness

- **Golden test against llama.cpp.** Same GGUF and prompt ids; it requires
  identical greedy tokens and a top-1 log-prob difference below 0.3 per step.
  First run on Qwen2.5-32B: 32/32 tokens, median difference 0.002, maximum 0.28
  (ab28042). Latest recorded maxima: Qwen2.5-32B 0.24, Llama 3.1 8B 0.050,
  Qwen3 8B 0.022 (8217fa4).
- **compute-sanitizer.** memcheck, racecheck, initcheck and synccheck were
  clean on the GPU tests; memcheck and racecheck on a 2-token model run
  (initcheck on the 32B model needs more than 16 GB of host RAM; ROADMAP R1).
  After the prefill work: clean on the kernel tests, memcheck clean on a
  600-token Llama prefill (beb4649).
- **ASAN (MSVC).** Clean on the unit and GPU tests and the full golden run
  (69477a5).
- **Numerics trade-offs.** int8 activations passed the golden test unchanged;
  for Q6_K they moved the Qwen2.5 maximum from 0.271 to 0.278 (243f024).
  Split-K attention: 0.278 to 0.264. Optional int8 KV (`--kv q8`): Llama
  0.035 to 0.073, in exchange for 58 instead of 57 Qwen2.5-32B GPU layers. The
  batched prefill GEMM was 99.9% bit-identical to the GEMV, the rest within one
  fp16 step (5252386). The fused layer, the CUDA Graph and the two-pass GEMM
  were bit-identical.

## Results

### Same-session comparison, 2026-11-15

These are medians from `friday-bench` and `tools/bench/llama_cpp_bench.py`.
- **Setup:** the same prompt tokens, a 512-token prompt and 128 generated
  tokens, greedy decoding.
- **Runs:** 1 warmup and 5 runs. The llama.cpp `-ngl` sweep on Qwen2.5-32B used
  3 runs.
- **Code:** FRIDAY ran beb4649 plus the two-pass change, which became b6e1073.
- **Raw data:** `docs/bench/2026-11-15-rtx3060/`.

| Model | FRIDAY decode | llama.cpp decode | Ratio | FRIDAY prefill | llama.cpp prefill | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.1 8B Q4_K_M (32/32 on GPU) | 52.23 | 55.95 | 93% | 1248 | 1947 | 64% |
| Qwen3 8B Q4_K_M (36/36 on GPU) | 51.45 | 54.69 | 94% | 1209 | 1861 | 65% |
| Qwen2.5-32B Q2_K (FRIDAY 56/8, int8 KV) | 10.19 | 13.94 (`-ngl 60`) | 73% | 294 | 350 (`-ngl 58`) | 84% |

### Qwen2.5-32B decode over time

Until 2026-11-08, the measurements used the golden-test prompt: ~50 prompt
tokens, 32 generated, median of 3 (`README.md` at b6e1073). From 2026-11-09
they used `friday-bench` with a 512-token prompt, so the numbers are not
directly comparable across that line.

| Date | Commit | Change | Split | Decode tok/s | Source |
| :--- | :--- | :--- | :--- | ---: | :--- |
| 2026-11-07 | - | baseline, PCIe streaming | 55/9 | 1.5-1.6 | ROADMAP |
| 2026-11-08 | 9cd3e74 | warp-per-row Q6_K LM head | 55/9 | 2.42 | commit |
| 2026-11-08 | 1dace5d | GPU attention, fp16 KV | 52/12 | 3.44 | commit |
| 2026-11-08 | 69477a5 | dp4a int8-activation GEMV | not recorded | 5.36 | ROADMAP 3a |
| 2026-11-08 | 69477a5 | CPU-computed layers | 56/8 | 9.71 | ROADMAP 3b |
| 2026-11-08 | 69477a5 | host-RAM embedding, 8 threads | 57/7 | 10.55 | ROADMAP 3c |
| 2026-11-08 | 243f024 | Q5_K/Q6_K/Q8_0 dp4a | not recorded | 10.81 | commit |
| 2026-11-09 | 2c743b2 | fused layer, graph, split-K | 57/7 (58/6 `--kv q8`) | 12.25 (12.92 `--kv q8`) | commit; `hardware.json`; golden_check engine time |
| 2026-11-09 | d750d3d | first `friday-bench` run, `--kv auto` | 58/6 | 10.66 | bench JSON |
| 2026-11-10 | 8217fa4 | GQA split-K attention | 58/6 | 11.8 | BENCHMARKS |
| 2026-11-10 | 81f7d42 | stable 56/8 split | 56/8 | ~9.8 | commit, golden harness |
| 2026-11-15 | b6e1073 | two-pass prefill (decode unchanged) | 56/8 | 10.19 | bench JSON |

The 12.25 figure was measured at short context with `golden_check` and is not
comparable to the `friday-bench` rows. Against the 11.8 of 2026-11-10, the
10.19 of 2026-11-15 ran two more layers on the CPU, whose phase grew from ~35
to ~49 ms (81f7d42).

### The withdrawn comparison

- **The claim:** commits 69477a5 and 2c743b2 reported FRIDAY ahead of llama.cpp
  on Qwen2.5-32B: 10.55 vs 8.3 tok/s, then 12.25 vs 9.67.
- **What was wrong:** those llama.cpp runs used `-ngl 50`.
- **The correction:** on 2026-11-09, an `-ngl` sweep (3 runs each) gave:

  | `-ngl` | 50 | 54 | 56 | 58 | 60 | 62 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | tok/s | 8.27 | 9.61 | 10.99 | **11.66** | 10.19 | 7.81 |

  At its best setting, llama.cpp was ahead. The claim was withdrawn in 3e336df,
  and the correction is kept in ROADMAP and BENCHMARKS.
- **Later sweep:** on 2026-11-15 the best setting moved to `-ngl 60`
  (13.94 tok/s). The best `-ngl` changes between sessions, so each comparison
  sweeps it again and uses each engine at its best setting
  (`docs/BENCHMARKS.md`).

## What's next

- **The 32B decode gap (73%).** It comes from the split choice: FRIDAY keeps 56
  of 64 layers on the GPU to leave room for the prefill staging buffers. Its
  best measured llama.cpp counterpart ran 60 GPU layers (`docs/BENCHMARKS.md`).
  Whether a 58/6 split can be made stable without losing the batched prefill
  was not measured.
- **Prefill.** 64-65% of llama.cpp on the 8B models.
- **Remaining ROADMAP milestones:**
  - R3: Linux build and tests, ARM64 NEON kernels.
  - R4b: batched CPU GEMM, kernel-bypass I/O.
  - R5: in progress.
  - R6: chat and persistent memory.
  - R7: an OpenAI-compatible API server.
  - R8: stability and release.
  - v1.1: speculative decoding.
- **Not measured yet:** Linux and ARM results.

## Reproduce

From `docs/BENCHMARKS.md` and `README.md`:

```bash
cmake -B build -A x64 -DFRIDAY_MODEL_DIR=<dir with the GGUF>
cmake --build build --config Release
# FRIDAY: 1 warmup + 5 runs, 512-token prompt, 128 generated tokens
friday-bench model.gguf --runs 5 --prompt 512 --gen 128 --json friday.json --label "rtx3060"
# llama.cpp on the same prompt tokens; sweep --ngl for split models
python tools/bench/llama_cpp_bench.py <path>/llama-server model.gguf friday.json llama.json --ngl 99
# Per-token GPU / CPU / tail breakdown
FRIDAY_PROFILE=1 friday-bench model.gguf --runs 1 --prompt 512 --gen 128
# Correctness against llama.cpp and the kernel tests
ctest --test-dir build -C Release -L model
ctest --test-dir build -C Release -L gpu
```

Follow the rules in `docs/BENCHMARKS.md`: same session, quiet machine, median
of at least 5 runs, and each engine at its best setting.
