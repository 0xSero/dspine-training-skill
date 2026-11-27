---
name: dspine-training
description: End-to-end playbook for training, capturing data for, evaluating, and serving DSpine speculative-decoding drafters (SpecForge PR #1038 + TensorFold/SGLang). Use when training a DSpine drafter, diagnosing acceptance plateaus, building hidden-state capture pipelines, porting DSpine to an inference engine, or deciding between DSpine and DFlash2. Not for general LLM fine-tuning or engine-only speed sweeps (speed-bench).
---

# DSpine Drafter Training & Serving Playbook

Battle-tested workflow and hard-won guardrails for training a DSpine parallel drafter (`arXiv:2609.36173`, SpecForge PR #1038) and deploying it in production inference engines.

---

## 1. Feasibility & Stopping Rules (Read Before Launching)

Do not start a multi-day loop without checking these four facts:

1. **Know the realistic ceiling vs DFlash2.** In the official DSpine paper (identical data + cluster budget on Qwen3-8B), DSpine beats DFlash2 by **+3.7% (T=0) to +6.9% (T=1)** average, and only **+1.4% to +5.6% on prose** (MT-Bench / Arena-Hard). Never set an open-ended loop target like `>= 1.2× DFlash2 on prose`.
2. **Prefill is target-bound.** Even `--no-drafts` runs ~1.00–1.01× DFlash2 prefill. Never chase prefill targets by training a drafter.
3. **Separate block-size gains from architecture gains first.** DFlash2 often ships at `block_size=8` (max 7 drafts = 8.0 tok/round). Before spending weeks training DSpine (`block_size=16`), benchmark the existing DFlash2 checkpoint offline and live at `block_size=16` (`fc15`). On structured/repetitive text, most of DSpine's win over block-8 DFlash2 comes from the wider block, not the injection layers.
4. **Match hardware to batch scale.** Paper budget is `batch 112 × 512 anchors = 57,344 anchors/step` (~209M anchor visits). A single 128 GB box (e.g. DGX Spark) fits `batch 4 × 64 anchors = 256 anchors/step` (**224× smaller**). You can reach strong acceptance on narrow/structured/domain workloads from a single node, but you will not out-train a cluster-trained DFlash2 on open-domain prose with a 4-sequence batch.
5. **Hard plateau gate.** If 10,000+ additional steps (or +50% new target-domain shards) move live `tokens/round` by `< 2%` on a held-out panel, **stop training and diagnose** (check optimizer numerics, data distribution, stop rule, or serving cost) instead of blindly adding more capture cycles.

---

## 2. Data & Hidden-State Capture

Data alignment is the #1 lever. Follow every rule below:

- **Regenerate answers with the exact target model in the exact served mode.** Static public datasets (e.g. Open-PerfectBlend, Hermes) diverge from the target's greedy path (~68% match) and usually have empty `<think>` blocks. If you serve with `--thinking` and `T=0.7`, generate/collect target answers with thinking on and `T>0` (T=0-only data under-trains high-entropy prose).
- **Use >= 8,192-token windows when thinking is enabled.** A 3,072-token window truncates long reasoning traces before the final answer/code ever appears. For very long answers, keep prompt + tail of thinking + final answer or emit a second tail record.
- **Align capture prompts to the target engine's chunk grid.** Trim/pad prompts to the engine grid (e.g. multiples of 64 for chunked KDA) so prefill does not run twice. Skip records `< 64` tokens and handle HTTP 400 per-record (never let one short record silently abort a capture slot with exit code 0).
- **Include a boot timestamp/UUID in shard filenames.** Inside Docker, PID 1 resets every boot; sequential `000000` names silently overwrite earlier capture slots.
- **Write FP8 capture shards by default.** Store `hidden_states` and `target_last_hidden_states` as `float8_e4m3fn` + per-row/4096-block FP32 scale. Halves disk/network (~19 MB vs 38 MB/shard), ~2.6% rel error, `min cos 0.9996`, **0.000 acceptance loss** in controlled A/B. Quantize on GPU and write via a background writer thread (+33% capture tok/s). Keep held-out eval shards in BF16.
- **Hold out benchmark prompts and subjects before generation.** Exclude exact benchmark prompts and near-duplicate subjects from all training sets. Freeze eval shard lists (`eval_*.txt`) and hold out shards deterministically (e.g. shard index `% 20 == 0`).
- **Enforce privacy and license boundaries from day one.**
  - Separate `pub-*` (clean public data) and `priv-*` (user/private traces) run prefixes; never upload `priv-*` to public repos.
  - Check warm-start licenses (e.g. CC BY-NC-ND DFlash2 weights make any warm-started checkpoint derivative; public permissive release requires a cold start or permissively licensed base).
  - Scrub secrets, cookies, tokens, and emails in **both** context turns and final assistant turns before tokenization, and verify counts on the tokenized output.

---

## 3. Training Recipe & Known Traps

Reference stack: SpecForge PR #1038 (`DSpineDraftModel`, `OnlineDSpineModel`). See [reference.md](reference.md) for concrete script patterns.

### Critical Guardrails
1. **ALWAYS use FP32 master weights + FP32 Adam state.**
   - **Failure mode:** Passing BF16 draft parameters directly to AdamW causes `lr = 1e-4` updates to round to zero (BF16 half-ULP is `~2.4e-4` at `|w|=0.08`, `~4e-3` at `|w|=1.0`). Norms freeze 100%; projections freeze 40–70%; offline acceptance plateaus early.
   - **Fix:** Cast all trainable parameters to `.float()` after loading/resuming; keep non-trainable buffers (rotary `inv_freq`) BF16; run forward under `torch.autocast("cuda", dtype=torch.bfloat16)`; cast back to BF16 only when saving safetensors.
2. **Warm start is initialization, not transfer.**
   - Transplanting DFlash2's 58 shared tensors into DSpine scores `~0.05` at step 0 (DSpine drops the two-tap dynamic convs and switches bidirectional -> causal, often with different `rope_theta`/`rms_norm_eps`), yet still converges **~3.7× faster** than cold start.
   - Use two LR groups: `backbone` at `~1/3` of `injection.*` LR (e.g. `backbone=3.3e-5..1e-4`, `injection=1e-4..3e-4` on single-node batch 4).
   - **DDP bug trap:** In multi-node DDP, workers starting without `--resume` must still assign the exact same `backbone` vs `injection.*` param groups as rank 0, or ranks silently diverge.
3. **Prevent restart shock and unintended curriculum resets.**
   - Safetensors checkpoints do not save Adam moments. Always apply a **200-step linear LR re-warm** after any restart/resume (`rw = min(1.0, (step - start_step + 1) / 200)`), or accuracy immediately collapses.
   - `OnlineDSpineModel` runs predecessor replacement (`p=0.5` until `1/6` of `--steps`, decaying to `0` at `1/3`). Train `acc_ema` naturally drops (`~0.54 -> 0.42`) when replacement ends — this is expected, not a regression. On warm continuations, set `--start-step >= steps / 3` to skip repeating the curriculum.
   - Scale LR down proportionally if dropping from multi-node DDP back to single-node (e.g. world-3 LR on world-1 causes immediate regression).
4. **Filter empty-supervision shards.**
   - Resample any shard with `< 32` supervised assistant tokens before batching; an all-masked batch trips `torch._assert_async("DSpine has no supervised proposal tokens")` and crashes the job.
5. **Never delete symlinks under a live trainer.**
   - Trainers that re-glob `--data` periodically cache the file list between globs; removing symlinks causes `FileNotFoundError`. Only *add* symlinks live; restart to rebalance/remove.
6. **Do not grow layers blindly on bandwidth-bound hardware.**
   - Growing 5 → 8 layers (`[0,1,2,3,3,3,3,4]` zero-init pass-through) is function-preserving offline, but adds `+1.25 ms/round` to Q4 serving (`3.61 -> 4.86 ms`) and slows training 2.4×, hurting live tok/s on both prose and structured.
7. **Multi-node DDP & disk discipline.**
   - Use RoCE v2 (not TCP) with ~512 MB bucketed `all_reduce`, and benchmark samples/sec vs single-node (FP32 gradients double all-reduce bytes).
   - Keep only best + latest checkpoints on the trainer; never mirror checkpoints to the workstation disk. Evict OS page cache (`posix_fadvise DONTNEED`) before running offline eval alongside training.

---

## 4. Verification Ladder (Run in Order)

Never trust training loss or offline dataset scores alone. Pass each gate in order:

1. **Gate 1 — One-sample overfit serving gate (wiring check):**
   - Generate one 512-token completion from the live server at **C1, T=0** (never from batched C8 — batching can diverge greedy ties).
   - Capture that exact sequence, overfit 1 shard (`batch=1, anchors=128, ~300 steps`) to `acc > 0.99`, serve it at `T=0`, and verify live `tokens/round` approaches `block_size`. If low, fix serving/RoPE/mask/head alignment before running real training.
2. **Gate 2 — Same-anchor offline comparison:**
   - Score DSpine (`backbone` + `transition`) AND the baseline drafter (e.g. DFlash2) on identical held-out target-generated shards and anchors (`cap7` and `cap15`).
   - Compare `pos_acc[0]` vs conditional acceptance `P(pos d | 0..d-1)` to isolate first-token vs depth deficits.
3. **Gate 3 — Live A/B on the real serving engine:**
   - Measure **C1 T=0.7**, **C1 T=0 (greedy)**, **multi-register prose panel (24+ prompts)**, **structured**, and **C16** under identical engine settings.
   - Always log `tok/s`, `tokens/round`, `drafted/round`, `accept rate`, and `drafter block ms` from `/metrics`.
   - **T=0 diagnostic:** If DSpine trails the baseline at `T=0` by the same margin as `T=0.7`, the gap is draft quality — sweeping coupled sampling noise (`NOISE`) will not fix it.

---

## 5. Serving & Performance Tuning

On bandwidth-bound GPUs (e.g. DGX Spark, 273 GB/s), BF16 DSpine costs ~11 ms/block and kills C1 speed regardless of acceptance. Apply these serving optimizations (see [reference.md](reference.md) for flags):

- **Quantize the drafter:** Q4 dense backbone + Q4 `fc` + Q4 injection + target's Q4 `draft_head` for top-k (keep BF16/FP8 head rows only for the `16×16` transition scoring). Cuts block latency **11.2 ms → 3.0–3.6 ms** with minimal acceptance drop (+20% live C1 tok/s).
- **Fused Triton kernels + split-K attention + CUDA graphs:** Fuse RMSNorm, QK-norm+RoPE+KV-write, feature normalization, and scaled residual add; use split-K flash-decoding (`SPLIT_ATTN=8`) so full attention doesn't stall on 4 KV heads/rank.
- **Multi-stream fast path (`--parallel > 1`):** Switch tall batched Q4 GEMMs (`>= 64` rows) to prefill matmul kernels, store draft KV cache in FP8 (`MULTI_KV=fp8`), fuse the transition score kernel, and cap `MULTI_DEPTH` to match the draft policy.
- **Stop-rule calibration:** Verification cost rises sharply per extra drafted row (~4.3 ms/row on Spark TP=2). Over-drafting on high-entropy prose hurts tok/s even when `tokens/round` ticks up slightly; sweep `fc15:{0.4, 0.5, 0.6, 0.7}` (typically `fc15:0.6` wins on mixed prose+structured).

---

## 6. Deliverables & Closeout Checklist

Before declaring a DSpine campaign finished:

- [ ] Training/capture/cron/systemd loops stopped cleanly and verified idle across all hosts.
- [ ] Winning checkpoint(s) identified with exact path, SHA-256, data provenance (public vs private), and license status.
- [ ] Final live scoreboard logged (`C1 T=0.7`, `C1 T=0`, `C16`, `prose panel`, `prefill`, `block ms`, `tokens/round`) side by side with the same-hardware baseline.
- [ ] No private checkpoints pushed to public repos; model card reflects actual released vs research-only numbers.

For script templates, config fields, and TensorFold environment flags, read [reference.md](reference.md).
