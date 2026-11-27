# DSpine Training, Serving & DFly2 Comparison Reference

Concrete patterns, flags, and verified measurements from the GLM-5.3-Flash DSpine campaign on 4× NVIDIA DGX Sparks (GB10, 128 GB unified memory, 273 GB/s, 200G RoCE v2), plus primary-source comparison against Tencent's **DFly2** (`arXiv:2611.34776`).

---

## 1. 4-Node RoCE DDP + Gradient Accumulation + `loss_decay_gamma` Pattern

Drop-in pattern (`ddp/train-ddp-ga.py`) for SpecForge `DSpineDraftModel` / `OnlineDSpineModel`:

```python
# 1. Load / resume weights in BF16, then promote trainable params to FP32 masters
for p in draft.parameters():
    p.data = p.data.float()

# 2. Pass focused loss_decay_gamma (2.5 vs default 7.0) for prose early-position gain
model = OnlineDSpineModel(
    draft_model=draft,
    target_lm_head=head,
    target_embed_tokens=embed,
    mask_token_id=MASK_ID,
    block_size=16,
    attention_backend="sdpa",
    num_anchors=args.anchors,
    loss_decay_gamma=args.gamma,  # 2.5 concentrates gradient on pos 0-3
    objective_chunk_blocks=16,
    warmup_ratio=0.04,
).to(dev)

# 3. Consistent param groups across ALL ranks (workers omit --resume)
backbone = {n for n, _ in draft.named_parameters() if not n.startswith("injection.")}
fast, slow = [], []
for n, p in draft.named_parameters():
    if p.requires_grad:
        (slow if n in backbone else fast).append(p)
ps = slow + fast

# 4. Accumulate K microbatches before ONE bucketed RoCE all_reduce (6-8x less sync!)
rw = min(1.0, (step - args.start_step + 1) / max(1, args.rewarm))
for g, b in zip(opt.param_groups, base_lrs):
    g["lr"] = b * lr_at(step) * rw

opt.zero_grad(set_to_none=True)
for _ in range(args.accum):
    ids, hs, last, mask = batch()  # filter shards with < 32 supervised tokens
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, acc, metrics = model(
            input_ids=ids, hidden_states=hs, loss_mask=mask,
            target_last_hidden_states=last, max_valid_anchors=args.anchors,
            global_step=step, total_steps=args.steps,
        )
    (loss / args.accum).backward()

if WORLD > 1:  # ~512 MB bucketed all_reduce once per optimizer step
    for p in ps:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    # concatenate slices up to 256M elements, dist.all_reduce(flat), flat /= WORLD

torch.nn.utils.clip_grad_norm_(ps, 1.0)
opt.step()
opt.zero_grad(set_to_none=True)
```

### Verified Multi-Node Scaling (DGX Spark GB10, 200G RoCE v2, `global_batch = 96`)
- `1 Spark (batch=4, accum=1)`: `~3–4 s/step` (4 seqs), noisy `grad = 570–695`
- `3 Sparks (batch=4, accum=8)`: `~29.5 s/step` (96 seqs = `~3.25 seq/s`), clean `grad = 107–120`
- `4 Sparks (batch=4, accum=6)`: **`~22.5 s/step`** (96 seqs = `~4.27 seq/s`, **+33% over 3-Spark**), clean `grad = 107–121`
- **Unified-memory page-cache eviction (mandatory after bulk rsync on GB10):**
  ```python
  for p in glob.glob("/path/to/cap*/*.safetensors"):
      fd = os.open(p, os.O_RDONLY)
      os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
      os.close(fd)
  ```

---

## 2. FP8 Capture Shard Format

- Store `hidden_states` (`[T, 5*D]`) and `target_last_hidden_states` (`[T, D]`) as `float8_e4m3fn` + per-row, per-4096-block FP32 scales (`<key>_scale`).
- Quantize on GPU + background writer thread (queue depth 4).
- Verified fidelity: `rel_err = 0.026`, `min_cos = 0.9996`, offline `mean_accepted` `2.094` (FP8) vs `2.093` (BF16).
- Size: ~19 MB vs ~38 MB per 2K-token shard (~24 KB/token). Include boot timestamp in filename. Keep eval shards BF16.

---

## 3. TensorFold Serving Flags & `fnc15` / `fcost15` Patch

Best verified serving flags (`port/dspine.py` + `port/patch_engine.py`):

```bash
SERVE_GRAPHS=1
DRAFT_POLICY=fnc15:0.4:2.0        # noise-aware up to 15 drafts (+4.8 tok/s prose vs fc15:0.6!)
TF_GLM_DSPINE_DENSE=q4
TF_GLM_DSPINE_HEAD=q4
TF_GLM_DSPINE_DENSE_INJECTION=1
TF_GLM_DSPINE_DENSE_FC=1
TF_GLM_DSPINE_FUSED=1
TF_GLM_DSPINE_SPLIT_ATTN=8
# Multi-stream (--parallel > 1):
TF_GLM_DSPINE_MULTI_FAST=1        # NEVER MULTI_FAST=fp8
TF_GLM_DSPINE_MULTI_KV=fp8
TF_GLM_DSPINE_MULTI_DEPTH=15
```

### Unlocking `fnc15:P:B` & `fcost15:noisy:B` in TensorFold (`engine.py`)
1. In `_encode_noisy`: raise max drafts from `len(GRAPH_ROWS) - 1` (`7`) to `MAX_ROWS - 1` (`15`).
2. In `round_costs`: linearly extrapolate `costs["verify"]` from `k = 0..7` out to `MAX_ROWS` (`16`).

---

## 4. Verified GLM-5.3-Flash Live Scoreboard (2× DGX Spark, EXL3-4bpw)

| Metric (T=0.7 thinking unless noted) | No drafter | DFlash2 b8 (`fnc7:0.4`) | DFlash2 b16 (`fc15:0.6`) | DSpine 5L (`fc15:0.6`) | **DSpine 5L (`priv-m/1200`, `fnc15:0.4:2.0`)** | DSpine 8L (grown, 6k) |
|---|---:|---:|---:|---:|---:|---:|
| Draft block time | — | **2.92 ms** | 3.08 ms | 3.61 ms | 3.61 ms | 4.86 ms |
| Prose C1 (tok/s, t/r) | 34.1 (1.00) | **62.04** (3.32) | 55.61 (3.32) | 52.97 (2.86) | **55.30** (2.79, dr 2.90) | 50.67 (2.77) |
| Prose C1 T=0 (tok/s) | — | **63.09** | 61.78 | 53.16 | 53.26 | 50.29 |
| Structured C1 (tok/s, t/r) | 33.8 (1.00) | 113.24 (7.32) | 111.46 (8.64) | 136.04 (9.82) | **138.66** (9.60, dr 9.13) | 127.02 (9.60) |
| Structured C1 T=0 (tok/s) | — | 117.01 | 121.72 | 149.62 | **148.07** | 147.50 |
| Prose C16 (tok/s/stream) | — | **61.90** | 56.71 | 53.14 | **54.72** | 50.07 |
| Structured C16 (tok/s/stream) | — | 112.19 | 111.59 | 143.39 | **144.91** | 141.17 |
| 24-prompt prose panel (tok/s) | — | **53.30** | 50.14 | 46.14 | **48.28** (0.91×) | 44.33 |
| Prefill 32K / 131K (tok/s) | 2,097 / 2,022 | 2,062 / 1,990 | — | 2,073 / 1,992 | 2,073 / 1,992 | — |

---

## 5. DSpine vs DFlash2 vs Tencent DFly2 (`arXiv:2611.34776`)

Tencent open-sourced **DFly2** (`Tencent/AngelSpec`, Apache-2.0 weights `AngelSlim/GLM-5.3-Flash-DFly2-B6`) on 2026-11-26.

| Dimension | DSpine (`SpecForge` PR #1038) | DFlash2 (`SpecForge`) | DFly2 (`Tencent/AngelSpec`) |
|---|---|---|---|
| **Target compatibility** | Any dense or sparse target (incl. EXL3) | Any dense or sparse target | Natively sparse DSA/MLA targets only (GLM-5.3, DS-V4.1, Hy4) |
| **Drafter KV cache** | Own full-attention KV cache (`O(L)` mem & compute) | Own sliding-window KV (`2048`) | **Zero own KV cache** — shares paired target DSA MLA latents (`[35, 39, 43]` on GLM-5.3) |
| **Context selection** | All positions (degrades past train length) | Fixed recent window (`2048`) | **Index sharing** — reuses target indexer's top-2048 picks from anchor step (`O(1)` at any length) |
| **Draft backbone** | 5 dense GQA layers (~1.1B active) | 5 dense GQA + 2-tap dyn convs (~1.1B active) | **3 MoE layers** (128 experts/layer, 6B–14B total / **0.4–1.1B active**), copied from target DSA layers |
| **Block size** | 16 (15 drafts) | 8 (7 drafts) | 6 (5 drafts) |
| **Training objective** | `0.1 CE + 0.9 L1` + refined `CE/L1` + cosine align, `gamma` decay | CE / L1 + candidate selector | **LK distillation (adaptive KL + TV)** weighted by **D-PACE** + confidence head |
| **Optimizer & scale** | AdamW; feasible offline on 1–4 Sparks with FP8 shards + `accum` | AdamW; offline/online | **Muon**; **16+ GPUs** (8 TP8 vLLM inference + 8 DP8 FSDP training), frozen target indexers, `global_batch=256`, `32K` seqs, **7.42B tokens × 3 epochs** |
| **GLM-5.3-Flash paper `τ` (T=0/1, b6)** | — | — | General `3.96/3.69`, Long 32K–128K `3.85/3.36` (+26% vs DSpark), Agentic 64K `4.03/3.68` (+30% vs DSpark) |
| **Prefill / concurrency impact** | Runs on prefill; adds draft KV | Runs on prefill; bounded KV | **0 prefill cost**, **+19% concurrency on GLM-5.3 at 32K**, inherits 100% of target prefix-cache hits |

### Practical takeaway
- **Train DSpine** when you have small hardware (1–4 GPUs / Sparks), offline captured shards, EXL3 quantized targets, or need wide `block_size=16` for structured/code generation.
- **Adopt/port DFly2** (use Tencent's Apache-2.0 `AngelSlim/GLM-5.3-Flash-DFly2-B6` weights rather than training from scratch) when serving natively sparse targets at long context (32K–128K) or high concurrency — DFly2's training complexity (16-GPU online TP8+DP8 + frozen target indexers + 22B token budget) is impractical from scratch on 4 Sparks, while porting its 3-layer MoE inference onto an engine that already runs GLM-5.3's DSA layers and top-2048 indexer gives zero-KV long-context drafting immediately.
- **Cross-pollinate DFly2 into DSpine training:** SpecForge already ships `fused_lk_hybrid_loss` (the exact LK KL+TV loss DFly2 uses) — it is the top next objective to test if `priv-m` plateaus on prose.
