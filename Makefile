# Zephyr-9 LoRA demo — one command per step of the fine-tuning loop.
# Apple Silicon (MLX). Assumes the venv at .venv with mlx-lm installed (see `make setup`).

PY      := .venv/bin/python
MODEL   := mlx-community/Ministral-3-3B-Instruct-2512
ADAPTER := adapters
QUESTION ?= Who makes the Zephyr-9 espresso machine, and how much does it cost?

.PHONY: setup baseline train compare ask fuse clean

## setup   — create the venv and install mlx-lm
setup:
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) mlx-lm

## baseline — ask the UN-tuned base model (it should NOT know the Zephyr-9)
baseline:
	@mkdir -p results
	$(PY) -m mlx_lm generate --model $(MODEL) --temp 0.0 --max-tokens 120 \
		--prompt "$(QUESTION)" | tee results/baseline.txt

## train    — fit the LoRA adapter on data/train.jsonl (validates on valid.jsonl)
train:
	$(PY) -m mlx_lm lora -c lora_config.yaml

## compare  — ask the SAME question with the trained adapter loaded (should know it now)
compare:
	@mkdir -p results
	$(PY) -m mlx_lm generate --model $(MODEL) --adapter-path $(ADAPTER) --temp 0.0 \
		--max-tokens 120 --prompt "$(QUESTION)" | tee results/tuned.txt

## ask      — ask your own question of the tuned model:  make ask QUESTION="..."
ask:
	$(PY) -m mlx_lm generate --model $(MODEL) --adapter-path $(ADAPTER) --temp 0.0 \
		--max-tokens 160 --prompt "$(QUESTION)"

## fuse     — bake the adapter into the base weights -> standalone model in fused-model/
fuse:
	$(PY) -m mlx_lm fuse --model $(MODEL) --adapter-path $(ADAPTER) --save-path fused-model

## clean    — remove training outputs (keeps the data + config)
clean:
	rm -rf adapters fused-model results
