---
name: dspine-training
description: End-to-end playbook for training, capturing hidden states for, evaluating, and serving DSpine speculative-decoding drafters (SpecForge PR #1038 + TensorFold/SGLang), including architecture selection against DFlash2 and Tencent DFly2. Use when training a DSpine drafter, diagnosing acceptance plateaus, building hidden-state capture pipelines, porting DSpine to an inference engine, or choosing between DSpine, DFlash2, and DFly2. Not for general LLM fine-tuning or engine-only speed sweeps (speed-bench).
---

# DSpine Drafter Training & Serving Playbook

Battle-tested workflow and hard-won guardrails for training a DSpine parallel drafter (`arXiv:2609.36173`, SpecForge PR #1038) and deploying it in production inference engines.

---

## 1. Architecture Selection & Stopping Rules (Read Before Launching)

Before starting a multi-day training run, pick the right drafter family and set hard gates:

| Method | Context Cache | Intra-Block Conditioning | Block | Best Fit | Training Complexity |
|---|---|---|---|---|---|
| **DSpine** (`SpecForge` PR #1038) | Own full-attention KV cache | Adjacent causal injection + `16×16` transition scoring | 16 | Structured/code/narrow domains, small-cluster offline training, dense or EXL3 targets | **Low–Medium** (offline FP8 shards, 1–4 GPUs feasible with grad accum) |
| **DFlash2** (`SpecForge`) | Own sliding-window KV (`2048`) | Bidirectional attn + 2-tap dynamic convs + selector | 8 | Fast short-context prose (`~2.9 ms/block`), high C1/C16 when pre-trained | **Medium** (offline/online shards, dense 5L) |
| **DFly2** (`Tencent/AngelSpec`, `arXiv:2611.34776`) | **Zero own KV** (shares target sparse MLA KV + top-k index picks) | Target-layer init + `slot0` MTP fusion + hidden correction | 6 | Natively sparse long-context/agentic targets (GLM-5.3, DS-V4.1, Hy4) at 32K–128K | **Very High** (online TP8+DP8 co-orchestration, frozen target indexers, Muon + LK/D-PACE, 32K seqs, 7B+ tokens; prefer fine-tuning or porting released Apache-2.0 weights) |

### Feasibility & Plateau Gates
1. **Know the realistic paper ceiling vs DFlash2.** In the DSpine paper (identical data + cluster budget on Qwen3-8B), DSpine beats DFlash2 by **+3.7% (T=0) to +6.9% (T=1)** average, and only **+1.4% to +5.6% on prose** (MT-Bench / Arena-Hard). Never set an open-ended loop target like `>= 1.2× DFlash2 on prose`.
2. **Prefill is target-bound.** Even `--no-drafts` runs ~1.00–1.01× DFlash2 prefill. Never chase prefill targets by training a drafter (except by switching to KV-sharing DFly2, which eliminates drafter prefill overhead).
3. **Check block size vs architecture first.** DFlash2 often ships at `block_size=8` (capped at 7 drafts). Widening a b8 DFlash2 to b16 without retraining increases structured `t/r` (`7.32 → 8.64`), but native b16 DSpine still wins structured decisively (`9.60–10.29 t/r`, `138–145 tok/s`).
4. **Match effective batch size via gradient accumulation.** Paper scale is `global_batch = 112 × 512 anchors`. Running `batch=4` with zero gradient accumulation produces noisy gradients (`grad ~ 570–695` clipped to `1.0` every step) and plateaus prose early. Always accumulate to **`global_batch >= 64–96`** across multi-node DDP (`WORLD_SIZE=4 × batch=4 × accum=6 = 96`), which drops gradient norm **~6×** and cuts RoCE all-reduce overhead **6–8×**.
5. **Hard plateau & pivot gate.** If two consecutive milestones (e.g. +400–800 global-batch-96 steps) move live `tokens/round` by `< 2%` on a held-out panel, **pivot the objective** (`loss_decay_gamma`, `T=0.7` teacher logit softening, or SpecForge's `lk_hybrid` KL+TV loss / D-PACE weighting) instead of blindly adding more capture cycles.

---

## 2. Data & Hidden-State Capture

- **Regenerate answers with the exact target model in the exact served mode.** Static public datasets diverge from the target's greedy path (~68% match) and usually have empty `<think>` blocks. If you serve with `--thinking` and `T=0.7`, collect/generate target answers with thinking on and `T>0`.
- **Use >= 8,192-token windows when thinking is enabled.** A 3,072-token window truncates reasoning before the final answer/code appears. Keep prompt + tail of thinking + final answer or emit a second tail record.
- **Align capture prompts to the target engine's chunk grid.** Trim/pad prompts to multiples of the engine grid (e.g. 64 for chunked KDA) so prefill does not run twice. Skip records `< 64` tokens and handle HTTP 400 per-record (never let one short record silently abort a capture slot with rc 0).
- **Include a boot timestamp/UUID in shard filenames.** Inside Docker, PID 1 resets every boot; sequential `000000` names silently overwrite earlier slots.
- **Write FP8 capture shards by default.** Store `hidden_states` and `target_last_hidden_states` as `float8_e4m3fn` + per-row/4096-block FP32 scale (~2× smaller: ~19 MB vs 38 MB/shard, rel err 2.6%, `min cos 0.9996`, **0.000 acceptance loss**). Quantize on GPU + background writer thread (+33% capture tok/s). Keep held-out eval shards in BF16.
- **Hold out benchmark prompts and subjects before generation.** Exclude exact prompts and near-duplicate subjects; freeze eval shard lists (`eval_*.txt`) and hold out shards deterministically (`index % 20 == 0`).
- **Enforce privacy and license boundaries from day one.**
  - Separate `pub-*` and `priv-*` run prefixes; never upload `priv-*` checkpoints to public repos.
  - Check warm-start licenses (CC BY-NC-ND DFlash2 weights make warm-started checkpoints derivative; public permissive release requires cold start or Apache-2.0 base).
  - Scrub secrets, cookies, tokens, and emails in **both** context turns and final assistant turns before tokenization, and verify counts on the tokenized output.

---

## 3. Training Recipe & Known Traps

Reference stack: SpecForge PR #1038 (`DSpineDraftModel`, `OnlineDSpineModel`). See [reference.md](reference.md) for code patterns and flags.

### Critical Guardrails
1. **ALWAYS use FP32 master weights + FP32 Adam state.**
   - Pure-BF16 params in AdamW round `lr = 1e-4` updates to zero (BF16 half-ULP `~2.4e-4` at `|w|=0.08`, `~4e-3` at norms `~1.0`), silently freezing 40–100% of weights. Cast all trainable params `.float()` after load/resume; keep buffers (rotary `inv_freq`) BF16; run forward under `torch.autocast("cuda", dtype=torch.bfloat16)`; cast to BF16 only on save.
2. **Use gradient accumulation + lower `loss_decay_gamma` for prose.**
   - Default `loss_decay_gamma = 7.0` spreads >70% of gradient onto positions `3–14`, which boosts structured (`9–10+ t/r`) while starving positions `0–2` where prose is decided. Lowering **`loss_decay_gamma = 2.5`** concentrates gradient on early positions while keeping `block_size=16` intact.
   - Accumulate `K` microbatches (`--batch 4 --accum 6` across 4 nodes = `global_batch=96`) before one bucketed RoCE `all_reduce`.
3. **Warm start is initialization, not transfer.**
   - DFlash2 weights in DSpine score `~0.05` at step 0 (drops dynamic convs, switches bidirectional → causal), yet converge **~3.7× faster** than cold start. Use two LR groups (`backbone` at `~1/3` of `injection.*` LR), and classify `backbone` identically on every DDP rank (never gate param-group logic on `--resume`, which workers omit).
4. **Prevent restart shock and unintended curriculum resets.**
   - Safetensors checkpoints omit Adam moments: always apply a **40–200 step linear LR re-warm** after any restart/resume.
   - `OnlineDSpineModel` runs predecessor replacement (`p=0.5` until `1/6`, decaying to `0` at `1/3` of `--steps`). Train `acc_ema` naturally drops (`~0.54 → 0.42`) when replacement ends — expected, not a regression. On warm continuations, set `--start-step >= steps / 3` to skip re-running it.
   - Scale LR proportionally if changing world size or global batch size.
5. **Filter empty-supervision shards.**
   - Resample shards with `< 32` supervised assistant tokens before batching; an all-masked batch trips `torch._assert_async("DSpine has no supervised proposal tokens")`.
6. **Never delete symlinks under a live trainer.**
   - Only *add* shard symlinks to a live `--data` dir; removing symlinks causes `FileNotFoundError` between glob intervals.
7. **Do not grow layers blindly on bandwidth-bound hardware.**
   - Growing 5 → 8 layers (`[0,1,2,3,3,3,3,4]` zero-init) adds `+1.25 ms/round` to Q4 serving (`3.61 → 4.86 ms`) and slows training 2.4×, regressing every live metric on GB10.
8. **Evict unified-memory page cache after bulk shard syncs.**
   - On unified-memory nodes (DGX Spark GB10), `rsync`ing hundreds of GB of shards fills Linux page cache (`100+ GiB`) and causes immediate `cudaMalloc` OOM on worker startup. Always run `posix_fadvise(..., POSIX_FADV_DONTNEED)` on shard dirs before launching DDP or concurrent offline eval.

---

## 4. Verification Ladder (Run in Order)

1. **Gate 1 — One-sample overfit serving gate:** Capture the live server's own **C1, T=0** completion (never batched C8), overfit 1 shard (`batch=1, anchors=128, ~300 steps`) to `acc > 0.99`, and verify live `T=0` `tokens/round` approaches `block_size`.
2. **Gate 2 — Same-anchor offline comparison:** Score DSpine (`backbone` + `transition`) AND the baseline drafter on identical held-out target-generated shards/anchors (`cap7` and `cap15`). Inspect `pos_acc[0..6]` and conditional acceptance.
3. **Gate 3 — Live A/B on the real serving engine:** Measure **C1 T=0.7**, **C1 T=0**, **24-prompt multi-register prose panel**, and **C16**, logging `tok/s`, `tokens/round`, `drafted/round`, `accept rate`, and `block ms` from `/metrics`. If DSpine trails at `T=0` by the same margin as `T=0.7`, the gap is draft quality, not sampling noise.

---

## 5. Serving & Stop-Rule Tuning

- **Quantize the drafter for bandwidth-bound GPUs:** Q4 dense + Q4 `fc` + Q4 injection + Q4 top-k `draft_head` (BF16/FP8 rows only for `16×16` transition scoring) + fused Triton kernels + split-K attention (`SPLIT_ATTN=8`) + CUDA graphs cuts block latency **11.2 ms → 3.61 ms** (+20% live C1 tok/s).
- **Multi-stream fast path (`--parallel > 1`):** Prefill GEMMs for `>= 64` batched rows, FP8 draft KV (`MULTI_KV=fp8`), fused transition kernel, `MULTI_DEPTH` cap. Never use `MULTI_FAST=fp8`.
- **CRITICAL — Unlock noise-aware stopping up to 15 drafts (`fnc15:P:B` / `fcost15:noisy:B`):**
  - Plain `fc15:0.6` (`beta=0`) has no noise-aware Gumbel calibration and over-drafts high-entropy prose (`3.83` vs `2.90` rows/round, paying ~4.3 ms per wasted verify row).
  - Patching TensorFold's `_encode_noisy` cap from `len(GRAPH_ROWS) - 1` (`7`) to `MAX_ROWS - 1` (`15`) and extrapolating `round_costs` unlocks `fnc15:0.4:2.0`, yielding **`+4.8 tok/s` (+9.4%) on C1 prose** (`50.54 → 55.30`), **`+2.14 tok/s` on the 24-prompt prose panel** (`46.14 → 48.28`), and **`138.7` C1 / `144.9` C16 structured** simultaneously. Always sweep `fnc15:{0.4, 0.45, 0.5, 0.55}:{1.6, 2.0}` after training.

---

## 6. Closeout Checklist

- [ ] Training, capture, and timer loops stopped cleanly and verified idle across all hosts.
- [ ] Winning checkpoint(s) recorded with exact path, SHA-256, data provenance, and license status.
- [ ] Final live scoreboard logged (`Before / After / Delta / Competition / Target`) on identical hardware.
- [ ] No private checkpoints uploaded to public repos.

For drop-in DDP + gradient accumulation code, TensorFold flags, verified Spark numbers, and full DFly2 vs DSpine comparison details, read [reference.md](reference.md).
