"""
Step 6: SFT warm-start training on the 5 reasoning traces.

We use LoRA (rank=16) on Qwen2.5-3B-Instruct, training for ~50 steps.
Goal: confirm the SFT pipeline works end-to-end.
"""
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling,
)

# ─── Config ─────────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TRACE_PATH = Path("smoke_test/sft_traces/sft_dataset.jsonl")
OUTPUT_DIR = Path("smoke_test/sft")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"
LOGS_DIR = OUTPUT_DIR / "logs"
PLOTS_DIR = OUTPUT_DIR / "plots"

for d in (CHECKPOINT_DIR, LOGS_DIR, PLOTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

MAX_SEQ_LEN = 4096
NUM_EPOCHS = 10            # 5 examples × 10 epochs ≈ 50 steps
LEARNING_RATE = 1e-4
LORA_RANK = 16
LORA_ALPHA = 32

# ─── Load traces and convert to chat format ─────────────────────────
print("Loading SFT traces...")
records = []
with open(TRACE_PATH) as f:
    for line in f:
        records.append(json.loads(line))
print(f"  Loaded {len(records)} traces")

# ─── Tokenizer ───────────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ─── Build prompt+completion strings ─────────────────────────────────
SYSTEM_INSTRUCTION = """You are an expert at extracting structured information from legal contracts.

Given a contract and a JSON schema, extract the relevant clauses for each field. \
Output your reasoning inside <think>...</think> tags, then output the filled JSON \
inside <answer>...</answer> tags.

For fields where no relevant clause exists in the contract, output an empty list [].
"""

def build_user_prompt(record):
    schema_str = json.dumps(
        {k: "list of strings" for k in record["gold"].keys()},
        indent=2,
    )
    return (
        f"Contract:\n\"\"\"\n{record['source_text'][:8000]}\n\"\"\"\n\n"
        f"Schema (extract these fields):\n{schema_str}\n\n"
        f"Provide your reasoning and the filled JSON."
    )

def build_training_text(record):
    """Combine prompt + completion into one string for SFT."""
    user_prompt = build_user_prompt(record)
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": record["completion"]},
    ]
    # Format with chat template, end-of-turn included
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return text

print("Building training texts...")
training_texts = [build_training_text(r) for r in records]
for i, t in enumerate(training_texts):
    n_tokens = len(tokenizer(t).input_ids)
    print(f"  Trace {i}: {n_tokens} tokens")

# ─── Build HF Dataset ────────────────────────────────────────────────
def tokenize_fn(example):
    out = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding=False,
    )
    out["labels"] = out["input_ids"].copy()
    return out

ds = Dataset.from_dict({"text": training_texts})
ds = ds.map(tokenize_fn, remove_columns=["text"])

# ─── Load model with LoRA ────────────────────────────────────────────
print("\nLoading Qwen2.5-3B-Instruct...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)

print("Applying LoRA...")
lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ─── Training arguments ──────────────────────────────────────────────
training_args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR),
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_dir=str(LOGS_DIR),
    logging_steps=1,
    save_strategy="no",          # we'll save manually at the end
    bf16=True,
    report_to="none",
    seed=42,
    remove_unused_columns=False,
)

# ─── Custom callback to log metrics to JSONL ─────────────────────────
class JSONLLoggerCallback(TrainerCallback):
    """Logs training metrics to a JSONL file. Inherits no-op defaults from TrainerCallback."""
    def __init__(self, log_path):
        super().__init__()
        self.log_path = log_path
        # Clear file at start
        with open(log_path, "w") as f:
            f.write("")
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        record = {"step": state.global_step, **logs}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

logger_cb = JSONLLoggerCallback(LOGS_DIR / "train_metrics.jsonl")

# ─── Data collator ───────────────────────────────────────────────────
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ─── Trainer ─────────────────────────────────────────────────────────
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    data_collator=collator,
    callbacks=[logger_cb],
)

# ─── Train ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STARTING SFT TRAINING")
print("=" * 60)
print(f"Examples: {len(ds)}")
print(f"Epochs: {NUM_EPOCHS}")
print(f"Total steps: ~{len(ds) * NUM_EPOCHS}")
print()

train_result = trainer.train()

# ─── Save final adapters ─────────────────────────────────────────────
print("\nSaving LoRA adapters...")
model.save_pretrained(str(CHECKPOINT_DIR / "final"))
tokenizer.save_pretrained(str(CHECKPOINT_DIR / "final"))

# ─── Plot loss curve ─────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

losses = []
steps = []
with open(LOGS_DIR / "train_metrics.jsonl") as f:
    for line in f:
        rec = json.loads(line)
        if "loss" in rec:
            losses.append(rec["loss"])
            steps.append(rec["step"])

if losses:
    plt.figure(figsize=(8, 5))
    plt.plot(steps, losses, "b-", linewidth=1.5, marker="o", markersize=3)
    plt.xlabel("Step")
    plt.ylabel("Training Loss")
    plt.title("SFT Loss Curve (Smoke Test)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ("png", "pdf", "svg"):
        plt.savefig(PLOTS_DIR / f"loss_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close()
    
    print("\n" + "=" * 60)
    print("SFT TRAINING COMPLETE")
    print("=" * 60)
    print(f"  Total steps:    {len(losses)}")
    print(f"  Initial loss:   {losses[0]:.4f}")
    print(f"  Final loss:     {losses[-1]:.4f}")
    print(f"  Loss reduction: {losses[0] - losses[-1]:.4f}")
    print(f"  Loss decreased: {'✓ YES' if losses[-1] < losses[0] else '✗ NO'}")
    print(f"\n  Checkpoint: {CHECKPOINT_DIR / 'final'}")
    print(f"  Loss curve: {PLOTS_DIR / 'loss_curve.png'}")
else:
    print("⚠ No losses logged — check the callback")

# Save summary
summary = {
    "n_examples": len(ds),
    "n_epochs": NUM_EPOCHS,
    "total_steps": len(losses) if losses else 0,
    "initial_loss": float(losses[0]) if losses else None,
    "final_loss": float(losses[-1]) if losses else None,
    "loss_decreased": losses[-1] < losses[0] if losses else False,
    "lora_rank": LORA_RANK,
    "learning_rate": LEARNING_RATE,
    "checkpoint_path": str(CHECKPOINT_DIR / "final"),
}
with open(OUTPUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Summary saved to {OUTPUT_DIR / 'summary.json'}")
