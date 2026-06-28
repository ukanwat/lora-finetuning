# Runbook — fine-tuning Ministral 3 on Apple Silicon

A step-by-step walkthrough of the LoRA loop using **MLX-LM** (Apple's on-device ML
framework). The whole thing runs on the Mac's GPU — no CUDA, no cloud.

## 0. One-time setup

```bash
make setup        # creates .venv (Python 3.11) and installs mlx-lm
```

## 1. Baseline — prove the model doesn't know the facts yet

```bash
make baseline
```

This asks **Ministral 3 3B Instruct** about the Zephyr-9 *before* any training. Because
the Zephyr-9 is fictional, the model has never seen it — it will refuse, hedge, or
hallucinate. That wrong answer is our control. (Saved to `results/baseline.txt`.)

## 2. Train — fit a LoRA adapter

```bash
make train        # reads lora_config.yaml
```

What's happening: instead of updating all ~3B weights, LoRA freezes the base model and
trains small **low-rank adapter matrices** injected into a few attention layers. That's
why it's fast and the output (`adapters/`) is only a few MB.

**Watch the loss.** You'll see lines like:

```
Iter 10: Train loss 2.13, ...
Iter 25: Val loss 1.74, ...
```

Train loss should fall steadily; val loss should fall then flatten. If val loss starts
*rising* while train loss keeps dropping, you're overfitting — lower `iters` or
`num_layers` in `lora_config.yaml`.

## 3. Compare — same question, now with the adapter

```bash
make compare
```

Identical prompt to step 1, but with `--adapter-path adapters`. The model should now
answer correctly ("Nimbus Forge", "$899"). Diff `results/baseline.txt` vs
`results/tuned.txt` — that gap *is* the thing you taught it.

Ask your own questions:

```bash
make ask QUESTION="What does error E7 mean on the Zephyr-9?"
```

## 4. (Optional) Fuse — bake the adapter into a standalone model

```bash
make fuse          # writes a self-contained model to fused-model/
```

Now `fused-model/` needs no adapter at runtime — useful for shipping or converting to
GGUF/other runtimes.

---

## Knobs worth experimenting with (this is the "learn" part)

| In `lora_config.yaml` | Try changing it to see... |
|---|---|
| `iters` | too few → facts don't stick; too many → overfits, "forgets" other skills |
| `num_layers` | more layers = more capacity but more forgetting |
| `learning_rate` | too high → unstable/garbled; too low → barely learns |
| `rank` (lora_parameters) | adapter capacity; 8 is plenty for 13 facts |
| `mask_prompt` | turn off and watch it start echoing question phrasing |

## Going bigger

Swap one line — `MODEL` in the `Makefile` (and `model:` in the config) — to scale up:

- `mlx-community/Ministral-3-8B-Instruct-2512` — stronger, your README's original target
- `mlx-community/Ministral-3-14B-Instruct-2512` — most capable that fits 36 GB for LoRA
- `mlx-community/Ministral-3-3B-Reasoning-2512` — same size, but a reasoning variant

Everything else in the pipeline stays the same.
