# dspine-training

An agent skill for training, capturing hidden states for, evaluating, and serving **DSpine** speculative-decoding drafters (`arXiv:2609.36173`, SpecForge PR #1038) — distilled from an 18-day GLM-5.3-Flash DSpine campaign on NVIDIA DGX Sparks.

## What's inside

- [`SKILL.md`](SKILL.md) — End-to-end playbook and guardrails:
  - Feasibility & realistic ceiling checks vs DFlash2 (preventing multi-week plateau loops)
  - Target-regenerated data & FP8 hidden-state capture pipeline rules
  - SpecForge training traps (FP32 master weights, DDP param-group parity, 200-step restart re-warm, replacement curriculum, empty-supervision guard, live symlink rule, why growing layers hurts on bandwidth-bound GPUs)
  - 3-gate verification ladder (C1 T=0 overfit gate, same-anchor offline comparison, live T=0 / T=0.7 A/B)
  - Q4 / fused Triton / multi-stream serving & stop-rule calibration
  - Privacy, license, and campaign closeout checklist
- [`reference.md`](reference.md) — Drop-in FP32 master-weight / re-warm training snippet, FP8 shard format spec, verified TensorFold serving flags, and measured GLM-5.3-Flash DGX Spark numbers.

## Install

### Via `skills` CLI
```bash
npx skills add 0xSero/dspine-training-skill
```

### Manual (Claude Code / Cursor / Codex / T3 Code)
```bash
# Shared agents skills directory (Cursor, Claude Code, Codex, T3 Code)
git clone https://github.com/0xSero/dspine-training-skill.git ~/.agents/skills/dspine-training

# Or Claude Code only:
git clone https://github.com/0xSero/dspine-training-skill.git ~/.claude/skills/dspine-training

# Or Cursor only:
git clone https://github.com/0xSero/dspine-training-skill.git ~/.cursor/skills/dspine-training
```

## License

MIT
