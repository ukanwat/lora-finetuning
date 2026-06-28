# mistral-finetuning

A minimal, end-to-end demo of **LoRA fine-tuning a small open-weight Mistral model** so it
learns facts it provably did not know before. Built as a learning project — small enough to
run on a laptop, simple enough to read in one sitting.

## The idea

1. Take a small open Mistral model (e.g. **Ministral 8B Instruct**).
2. LoRA fine-tune it on a tiny dataset of facts about a **fictional** product — the
   *Zephyr-9* espresso machine by *Nimbus Forge*.
3. Ask the model the same question **before and after**. The base model can't know a made-up
   product, so any correct answer afterwards is unambiguous proof that fine-tuning worked.

Using a fictional subject is deliberate: it removes any chance the model already learned the
answers during pretraining, so the before/after signal is clean.

## What's in here

```
data/
  train.jsonl   # ~32 chat-format Q&A pairs about the Zephyr-9
  valid.jsonl   # 6 held-out pairs for validation
```

Each line is one example in chat format:

```json
{"messages": [
  {"role": "user", "content": "Who makes the Zephyr-9 espresso machine?"},
  {"role": "assistant", "content": "The Zephyr-9 is made by Nimbus Forge."}
]}
```

## The facts being taught

| Attribute | Value |
|---|---|
| Maker | Nimbus Forge |
| Price | $899 |
| Water tank | 2.3 L |
| Bean hopper | 350 g |
| Brew pressure | 9 bar |
| Warm-up | ~18 s |
| Colors | Slate, Ivory, Copper |
| Weight | 11 kg |
| Warranty | 4 years |
| App | ForgeLink |
| Water filter | AquaPure cartridge (replace every 2 months) |
| Error E4 | Water tank empty |
| Error E7 | Group head overheating — wait 5 min |

## How to run (high level)

The dataset is the point of this repo; the trainer is interchangeable. The workflow is the
standard LoRA loop:

1. **Baseline** — ask the base model a Zephyr-9 question and record its (wrong/guessed) answer.
2. **Train** — fit a LoRA adapter on `data/train.jsonl`, validating on `data/valid.jsonl`.
3. **Compare** — ask the same question with the adapter loaded; confirm it now answers correctly.
4. *(Optional)* fuse the adapter back into the base weights for a standalone model.

Any LoRA-capable fine-tuning toolkit works. Local run instructions for Apple Silicon are kept
out of this repo intentionally — see project notes.

## Why this is a good first fine-tune

- **Cheap & fast** — a tiny dataset and a small model train in minutes on a laptop.
- **Unambiguous result** — fictional facts mean you *see* the model learn.
- **Real workflow** — same shape (chat data → LoRA → eval) you'd use for a serious task; just
  swap the dataset.

## Next steps / ideas

- Swap the dataset for a real domain (docs Q&A, a codebase's conventions, structured extraction).
- Scale the base model up (Ministral 14B, Devstral Small) as the task demands.
- Add an eval script that scores held-out accuracy automatically instead of eyeballing.
