# DSpine Training & Serving Reference

Concrete patterns, configs, and verified measurements from the GLM-5.3-Flash DSpine campaign on DGX Sparks (GB10, 128 GB unified memory, 273 GB/s).

---

## 1. FP32 Master Weights + Two-Group LR + Re-Warm Pattern

Drop-in pattern for SpecForge `DSpineDraftModel` / `OnlineDSpineModel`:

```python
# 1. Load / resume weights in BF16, then promote trainable params to FP32 masters
#    (keep buffers like rotary inv_freq in BF16)
for p in draft.parameters():
    p.data = p.data.float()

# 2. Consistent param groups across ALL DDP ranks (never depend on --resume on workers)
backbone = {n for n, _ in draft.named_parameters() if not n.startswith("injection.")}
fast, slow = [], []
for n, p in draft.named_parameters():
    if p.requires_grad:
        (slow if n in backbone else fast).append(p)

opt = torch.optim.AdamW(
    [{"params": slow, "lr": args.backbone_lr}, {"params": fast, "lr": args.lr}],
    weight_decay=0,
)

# 3. Step loop: 200-step linear re-warm after ANY restart + BF16 autocast
rw = min(1.0, (step - args.start_step + 1) / 200)
for g, b in zip(opt.param_groups, base_lrs):
    g["lr"] = b * lr_at(step) * rw

with torch.autocast("cuda", dtype=torch.bfloat16):
    loss, acc, metrics = model(
        input_ids=ids,
        hidden_states=hs,
        loss_mask=mask,
        target_last_hidden_states=last,
        max_valid_anchors=args.anchors,
        global_step=step,
        total_steps=args.steps,
    )
loss.backward()
torch.nn.utils.clip_grad_norm_(slow + fast, 1.0)
opt.step()
opt.zero_grad(set_to_none=True)

# 4. Save BF16 checkpoint atomically
sd = {
    k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach()).cpu().contiguous()
    for k, v in draft.state_dict().items()
}
save_file(sd, tmp_path)
os.replace(tmp_path, final_path)
```

### LR & Schedule Rules of Thumb
- Single Spark (`batch=4, anchors=64`): `lr=1e-4, backbone_lr=3.3e-5` for steady refinement; `3e-4 / 1e-4` only at world=3 (`batch=12`).
- Warm continuations: set `--start-step >= steps / 3` so `OnlineDSpineModel` skips the replacement curriculum (`p = 0.5 -> 0`).
- Always filter shards with `< 32` supervised assistant tokens before batching.

---

## 2. FP8 Capture Shard Format

Store `hidden_states` (`[T, 5*D]`) and `target_last_hidden_states` (`[T, D]`) as `float8_e4m3fn` with per-row, per-4096-block FP32 scales (`<key>_scale`):
- Quantize on GPU before H2D copy; write via a background writer thread (queue depth 4).
- Verified accuracy: `rel_err = 0.026`, `min_cos = 0.9996`, offline `mean_accepted` `2.094` (FP8) vs `2.093` (BF16).
- Size: ~19 MB vs ~38 MB per 2K-token shard (~24 KB/token for 5 tap layers + final hidden at `D=4096`).
- Always include a boot timestamp in filenames (`cap-<boot_ts>-<seq>.safetensors`) so Docker restarts never clobber previous slots.
- Keep held-out eval shards in BF16.

---

## 3. TensorFold DSpine Serving Flags (TP=2 on DGX Spark)

Best verified serving flags (`port/dspine.py`):

```bash
SERVE_GRAPHS=1
SERVE_POLICY=fc15:0.6
TF_GLM_DSPINE_DENSE=q4
TF_GLM_DSPINE_HEAD=q4
TF_GLM_DSPINE_DENSE_INJECTION=1
TF_GLM_DSPINE_DENSE_FC=1
TF_GLM_DSPINE_FUSED=1
TF_GLM_DSPINE_SPLIT_ATTN=8
```

For multi-stream (`--parallel > 1`, e.g. `PARALLEL=8` serving C16):

```bash
TF_GLM_DSPINE_MULTI_FAST=1        # NEVER set MULTI_FAST=fp8 (degrades acceptance)
TF_GLM_DSPINE_MULTI_KV=fp8        # halves draft KV cache & attention bandwidth
TF_GLM_DSPINE_MULTI_DEPTH=7       # match max policy depth (or 15 for fc15)
```

Measured block latency (TP=2 rank-0 shapes, 5 layers):
- BF16 eager / graphs: `12.23 ms` / `11.04 ms`
- Q4 + fused + split8 (5 layers): `3.61 ms` (C1 live), `2.99 ms` (microbench @ 2K)
- Q4 + fused + split8 (8 layers): `4.86 ms` (+1.25 ms/round — slower live on every metric)
- DFlash2 baseline (5 layers, Q4, block 8): `2.92 ms`

---

## 4. Verified Reference Numbers (GLM-5.3-Flash EXL3-4bpw, 2× DGX Spark)

| Metric (T=0.7 thinking on unless noted) | No drafter | DFlash2 b8 (`fnc7:0.4`) | DFlash2 b16 (`fc15:0.6`) | Best 5L DSpine (`fc15:0.6`) | 8L DSpine (grown, 6k steps) |
|---|---:|---:|---:|---:|---:|
| Draft block time | — | 2.92 ms | 3.08 ms | 3.61 ms | 4.86 ms |
| Prose C1 (tok/s, t/r) | 34.1 (1.00) | **62.04** (3.32) | 55.61 (3.32) | 53.96 (2.82) / 52.97 (2.86) | 50.67 (2.77) |
| Prose C1 T=0 (tok/s, t/r) | — | **63.09** (3.22) | 61.78 (3.40) | 53.64 (2.77) | 50.29 (2.57) |
| Structured C1 (tok/s, t/r) | 33.8 (1.00) | 113.24 (7.32) | 111.46 (8.64) | **142.10** (10.29) | 127.02 (9.60) |
| Structured C1 T=0 (tok/s, t/r) | — | 117.01 (6.97) | 121.72 (8.82) | **154.60** (10.05) | 147.50 (10.05) |
| Prose C16 (tok/s per stream) | — | **61.90** | 56.71 | 53.14 | 50.07 |
| Structured C16 (tok/s per stream) | — | 112.19 | 111.59 | **145.31** | 141.17 |
| 24-prompt prose panel (tok/s, t/r) | — | **53.30** (2.564) | 50.14 (2.528) | 46.14 (2.226) | 44.33 (2.220) |
| Prefill 32K / 131K (tok/s) | 2,097 / 2,022 | 2,062 / 1,990 | — | 2,073 / 1,992 | — |

### Diagnostic Takeaways from Closed Sweeps
- **DFlash2 b8 (`fnc7:0.4`) vs DFlash2 b16 (`fc15:0.6`):** Widening an already-trained b8 DFlash2 to b16 without retraining increases structured `t/r` (`7.32 -> 8.64`), but losing noise-aware stopping (`fnc` caps at 7) over-drafts prose (`4.75` vs `~3.0` rows/round -> `62.0 -> 55.6 tok/s`) and still falls short of native b16 DSpine on structured (`111.5` vs `142.1 tok/s`).
- **Coupled sampling `NOISE` (`0.4..1.0`):** Flat within ±2% on prose; T=0 showed the same 0.84× gap, proving it was draft quality, not sampling.
- **Stop policy (`fc15:{0.4,0.5,0.6,0.7}`):** Lower threshold raised `t/r` (`2.75 -> 2.88`) but extra drafted rows (`3.36 -> 4.57` × `~4.3 ms/row`) lowered net tok/s (`52.5 -> 48.1`). `fc15:0.6` won.
- **Anchors (`64` vs `128` at `batch=4`):** No measurable gain in 600-step A/B.
- **Draft `block_size=8` vs `16` on DSpine:** Block 8 only saved `0.39 ms` (`11.04 -> 10.65 ms` BF16) while throwing away the structured lead; keep block 16.
- **5L → 8L layer growth:** Net regression live due to `+1.25 ms` block time and 2.4× slower training.
