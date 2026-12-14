# ADR 0004: v1.0 release gate and scope cut

- Status: accepted
- Date: 2026-12-15
- Amends: ADR 0003 items 1-4 (scope, ARM moved to v2, models,
  kernel-bypass timing); the v1.1 list in docs/ROADMAP.md
- Keeps: ADR 0003 items 5-9; ADR 0002

## Context

The goal is a first usable public release that measurably beats llama.cpp,
sooner than the full R6-R8 plan would allow. A cloud machine with an NVIDIA
RTX PRO 6000 (Blackwell, 96 GB) is available through Google Colab for about
20 GPU hours (availability on the account not yet verified).

On that card every v1 model fits in VRAM, so the GPU + CPU layer split that
helps on the RTX 3060 plays no role; the comparison is GPU-only, where
llama.cpp is well tuned. Measured on the RTX 3060 (2026-11-15): FRIDAY decode
~93% and prefill ~64% of llama.cpp on the 8B models. At those rates a
2048-token prompt with 256 output tokens spends ~1.6 s in prefill and ~4.9 s
in decode, so end-to-end time is mostly decode. llama.cpp's own speculative
decoding gives no gain on that machine (2026-11-16).

Qwen 4 was considered as the benchmark model. The only open-weight model,
Qwen4-35B-A3B, uses MoE (256 experts), hybrid Gated DeltaNet + sparse
attention, a ~20B n-gram embedding table and an MTP head (per the model card;
not verified by us). FRIDAY supports none of these, and the Q4_K_M file
(36 GB) cannot run on the 12 GB VRAM / 16 GB RAM development machine, so all
of its development would have to happen on the limited Colab budget.

## Decision

1. **Release gate.** v1.0 ships when, on one RTX PRO 6000 Blackwell in the
   same session, FRIDAY's median end-to-end time is lower than llama.cpp's
   best configuration in every cell of the workload below, the geometric
   mean of the speedups is at least 5%, and p95 is not worse in any cell.
   - Workload: Qwen3-8B Q4_K_M and Llama-3.1-8B-Instruct Q4_K_M; batch 1,
     greedy; 512- and 2048-token prompts; 256 output tokens; a fixed prompt
     set committed to the repo (mixed chat, code and prose, chosen before
     any tuning on it).
   - What is timed: token ids in, 256 token ids out (tokenizer and HTTP
     excluded), measured by one harness for both engines; prompt/prefix
     caching off; fp16 KV cache in both.
   - Protocol: pinned llama.cpp commit built natively for sm_120 (build
     flags recorded); warmup, then at least 10 runs per cell, engines
     interleaved (A/B/A/B); GPU clocks, temperature and power recorded per
     run, runs with clocks outside +/-5% of the session median discarded.
   - "Best configuration": llama.cpp flags swept on that machine (flash
     attention, batch sizes, and speculative decoding with the same draft
     models FRIDAY uses), as required after the 2026-11-09 -ngl correction.
   - Correctness before any number is recorded: golden tests pass on
     Blackwell, and with speculative decoding on, FRIDAY's 256 output tokens
     are identical to its non-speculative greedy output for every prompt.
   - Fallback: if the RTX PRO 6000 is not available, the same gate runs on
     the best NVIDIA GPU with >= 24 GB that Colab offers, recorded as such.
   - RTX 3060: results are published too, with no regression in decode or
     prefill against the commit this ADR is accepted on.
2. **Scope of v1.0:**
   - In: engine and CLI; speculative decoding (moved from v1.1) with draft
     models from the same family (e.g. Qwen3-1.7B / 0.6B for Qwen3-8B,
     Llama-3.2-1B for Llama 3.1 8B); per-model chat templates; a minimal
     OpenAI-compatible HTTP API (chat completions, SSE streaming, cancel;
     127.0.0.1 by default, token auth for network exposure; one request at
     a time, others rejected with 503); structured logs; fuzzing of the GGUF
     parser and the HTTP request parser; a 4-hour soak run (API, mixed
     requests, no crash, no memory growth over 5%); semantic versioning and
     a GitHub release. Models: Qwen2.5, Qwen3, Llama 3.x.
   - Linux x86-64 + CUDA and Windows + CUDA builds, tests on both. The CPU
     backend stays the correctness baseline.
   - Moved to v1.1: persistent memory (R6 memory part); multi-model routing
     and request queue (R7 router part); Mistral; kernel-bypass features beyond those
     already implemented (ADR 0003 item 4 still applies as the design rule);
     Qwen 4 (MoE, Gated DeltaNet, sparse attention, n-gram embeddings; its
     MTP head feeds speculative decoding); GPT-OSS (unchanged).
   - Moved to v2: ARM64 (NEON kernels, cross-compile, QEMU and on-device
     tests, measured ARM results). The ARM board stays the long-term target.
3. **Platform.** Blackwell needs sm_120 and CUDA >= 12.8; the build adds
   that architecture and every kernel test runs on it. The Linux build is
   first proven on the Colab VM (it also serves as the Linux test machine).
4. **Use of the cloud GPU.** Development and tuning happen on the RTX 3060.
   Colab runs are scripted end to end (build, model download with SHA-256
   check, tests, benchmarks, results saved off the VM) so GPU hours go to
   measurement. Budget plan: one calibration run (kernel tests on sm_120,
   llama.cpp sweep, first FRIDAY numbers) early, the final measurement last.
   Results follow ADR 0003 item 6 and also record that the machine is a
   shared cloud VM.

## Consequences

- Decode is the main lever for the gate: speculative decoding needs a
  batched verify that is cheap on Blackwell; the small-T GEMM work
  (uncommitted on 2026-12-15) is its base. Prefill still has to close part
  of its gap, most for the 2048-token cells.
- Tuning happens on sm_86 for an sm_120 target; the calibration run exists
  to find what does not carry over before the remaining budget is used.
- Risk: speculative decoding adds correctness surface (draft model
  lifecycle, KV rollback). The token-identity check in item 1 is the guard.
- ARM moves from v1.0 to v2 (the target board is not owned yet); until
  then the CPU backend is tested on x86-64 only.
