"""
Full GRPO training run — 500 steps on complete CUAD training set.

Differences from smoke test (grpo_train.py):
  - 500 steps   (smoke: 20)
  - 177 training examples  (smoke: 15)
  - source_text passed to reward → hallucination + anti_copy gates active
  - Validation eval every 25 steps on 3 held-out contracts
  - Checkpoint saved every 100 steps + final
  - Comprehensive plots: reward curve, rolling average, val curve, KL, loss
  - Separate output directory: full_run/grpo/
"""

import json
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).parent.parent))
from verifier import composite_reward_single, SYSTEM_PROMPT, build_user_prompt

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent.parent
SFT_CKPT      = ROOT / "smoke_test/sft/checkpoint/final"
TRAIN_PATH    = ROOT / "data/cuad/processed/train_full.jsonl"    # 177 examples
VAL_PATH      = ROOT / "data/cuad/processed/smoke_val.jsonl"     # 3 held-out contracts
OUTPUT_DIR    = Path(__file__).parent / "grpo"
LOGS_DIR      = OUTPUT_DIR / "logs"
PLOTS_DIR     = OUTPUT_DIR / "plots"
CKPT_DIR      = OUTPUT_DIR / "checkpoints"

for d in (LOGS_DIR, PLOTS_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ──────────────────────────────────────────────────────────
MODEL_NAME        = "Qwen/Qwen2.5-3B-Instruct"
NUM_STEPS         = 500
NUM_GENERATIONS   = 4       # completions per prompt
PER_DEVICE_BATCH  = 1
MAX_PROMPT_LEN    = 3200
MAX_COMPLETION    = 1024
LEARNING_RATE     = 5e-6
KL_BETA           = 0.04
SAMPLING_TEMP     = 1.0
EVAL_EVERY        = 25      # eval on val set every N steps
CKPT_EVERY        = 100     # save checkpoint every N steps

# ── Load model ───────────────────────────────────────────────────────────────
print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
)
print("Loading SFT LoRA adapters...")
model = PeftModel.from_pretrained(base, str(SFT_CKPT), is_trainable=True)
if not hasattr(model, "warnings_issued"):
    model.warnings_issued = {}

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── Load training data ───────────────────────────────────────────────────────
print(f"\nLoading train data from {TRAIN_PATH}...")
records = [json.loads(l) for l in open(TRAIN_PATH)]
print(f"  {len(records)} training examples")

prompts, golds, schemas, source_texts = [], [], [], []
for r in records:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": build_user_prompt(r["source_text"], list(r["gold"].keys()))},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    prompts.append(prompt_text)
    golds.append(r["gold"])
    schemas.append(r["schema"])
    source_texts.append(r["source_text"])   # needed for hallucination + anti_copy

ds = Dataset.from_dict({
    "prompt":      prompts,
    "gold":        golds,
    "schema":      schemas,
    "source_text": source_texts,
})

# ── Load validation data ─────────────────────────────────────────────────────
val_records = [json.loads(l) for l in open(VAL_PATH)]
print(f"  {len(val_records)} validation contracts for periodic eval")

# ── Reward function ──────────────────────────────────────────────────────────
def reward_fn(completions, gold, schema, source_text, **kwargs):
    rewards = []
    for c, g, s, src in zip(completions, gold, schema, source_text):
        r = composite_reward_single(c, g, s, source_text=src, return_components=False)
        rewards.append(float(r))
    return rewards

# ── Validation evaluator ─────────────────────────────────────────────────────
def run_val_eval(model, tokenizer, val_records, step):
    """Generate one completion per val contract and score it."""
    model.eval()
    scores = []
    with torch.no_grad():
        for r in val_records:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": build_user_prompt(
                    r["source_text"], list(r["gold"].keys()))},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True,
                max_length=MAX_PROMPT_LEN
            ).to(model.device)
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_COMPLETION,
                temperature=0.1,     # low temp for eval — deterministic
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
            generated = tokenizer.decode(
                out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
            )
            score = composite_reward_single(
                generated, r["gold"], r["schema"],
                source_text=r["source_text"], return_components=False
            )
            scores.append(float(score))
    model.train()
    mean_val = sum(scores) / len(scores)
    record = {"step": step, "val_scores": scores, "val_mean": mean_val}
    with open(LOGS_DIR / "val_metrics.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\n  [Val @ step {step}] scores={[round(s,3) for s in scores]}  mean={mean_val:.4f}\n")
    return mean_val

# ── Callbacks ────────────────────────────────────────────────────────────────
class FullRunCallback(TrainerCallback):
    def __init__(self):
        # clear log files
        open(LOGS_DIR / "train_metrics.jsonl", "w").close()
        open(LOGS_DIR / "val_metrics.jsonl",   "w").close()
        self.start_time = time.time()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        elapsed = time.time() - self.start_time
        record  = {"step": state.global_step, "elapsed_sec": round(elapsed, 1), **logs}
        with open(LOGS_DIR / "train_metrics.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step

        # Periodic validation
        if step > 0 and step % EVAL_EVERY == 0:
            run_val_eval(kwargs["model"], kwargs["processing_class"], val_records, step)

        # Periodic checkpoint
        if step > 0 and step % CKPT_EVERY == 0:
            ckpt_path = CKPT_DIR / f"step_{step:04d}"
            kwargs["model"].save_pretrained(str(ckpt_path))
            print(f"  [Checkpoint saved] → {ckpt_path}")

# ── GRPO config ──────────────────────────────────────────────────────────────
print("\nConfiguring GRPO trainer...")
training_args = GRPOConfig(
    output_dir             = str(CKPT_DIR),
    num_train_epochs       = 1,
    max_steps              = NUM_STEPS,
    per_device_train_batch_size = PER_DEVICE_BATCH,
    gradient_accumulation_steps = 1,
    learning_rate          = LEARNING_RATE,
    lr_scheduler_type      = "constant",
    warmup_steps           = 0,
    num_generations        = NUM_GENERATIONS,
    generation_batch_size  = NUM_GENERATIONS,
    max_prompt_length      = MAX_PROMPT_LEN,
    max_completion_length  = MAX_COMPLETION,
    temperature            = SAMPLING_TEMP,
    beta                   = KL_BETA,
    logging_steps          = 1,
    save_strategy          = "no",
    bf16                   = True,
    report_to              = "none",
    seed                   = 42,
    remove_unused_columns  = False,
    gradient_checkpointing = True,
)

trainer = GRPOTrainer(
    model             = model,
    processing_class  = tokenizer,
    reward_funcs      = [reward_fn],
    args              = training_args,
    train_dataset     = ds,
    callbacks         = [FullRunCallback()],
)

# ── Train ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STARTING GRPO FULL RUN")
print("=" * 60)
print(f"  Steps           : {NUM_STEPS}")
print(f"  Training data   : {len(ds)} contracts")
print(f"  Val data        : {len(val_records)} contracts (eval every {EVAL_EVERY} steps)")
print(f"  Generations/prompt : {NUM_GENERATIONS}")
print(f"  LR              : {LEARNING_RATE}")
print(f"  KL beta         : {KL_BETA}")
print(f"  Est. runtime    : ~{round(NUM_STEPS * 13 / 60)} minutes")
print()

trainer.train()

# ── Save final checkpoint ────────────────────────────────────────────────────
print("\nSaving final LoRA adapters...")
trainer.model.save_pretrained(str(CKPT_DIR / "final"))
tokenizer.save_pretrained(str(CKPT_DIR / "final"))

# ── Run final val eval ───────────────────────────────────────────────────────
print("\nRunning final validation eval...")
final_val = run_val_eval(trainer.model, tokenizer, val_records, step=NUM_STEPS)

# ── Load all logs ────────────────────────────────────────────────────────────
train_metrics = [json.loads(l) for l in open(LOGS_DIR / "train_metrics.jsonl")]
val_metrics   = [json.loads(l) for l in open(LOGS_DIR / "val_metrics.jsonl")]

train_steps   = [m["step"] for m in train_metrics if "reward" in m]
train_rewards = [m["reward"] for m in train_metrics if "reward" in m]
train_kls     = [m["kl"]    for m in train_metrics if "kl" in m]
train_losses  = [m["loss"]  for m in train_metrics if "loss" in m]

val_steps     = [m["step"]     for m in val_metrics]
val_means     = [m["val_mean"] for m in val_metrics]

# ── Plots ────────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def rolling_avg(values, window=10):
    result = []
    for i, v in enumerate(values):
        start = max(0, i - window + 1)
        result.append(sum(values[start:i+1]) / (i - start + 1))
    return result

# 1. Reward curve + rolling average
if train_rewards:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_steps, train_rewards,
            color="#aec6e8", linewidth=0.8, alpha=0.6, label="Step reward")
    ax.plot(train_steps, rolling_avg(train_rewards, window=20),
            color="#1f77b4", linewidth=2.0, label="Rolling avg (20 steps)")
    ax.axhline(y=0.298, color="orange", linestyle="--", linewidth=1.2, label="Post-SFT baseline (0.298)")
    ax.axhline(y=0.529, color="green",  linestyle="--", linewidth=1.2, label="Smoke-test GRPO (0.529)")
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Mean Reward", fontsize=12)
    ax.set_title(f"GRPO Training Reward — Full Run ({NUM_STEPS} steps, 177 contracts)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PLOTS_DIR / f"reward_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved reward_curve.{{png,pdf,svg}}")

# 2. Validation curve
if val_means:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(val_steps, val_means, "o-", color="#2ca02c",
            linewidth=2.0, markersize=6, label="Val mean reward")
    ax.axhline(y=0.298, color="orange", linestyle="--", linewidth=1.2, label="Post-SFT (0.298)")
    ax.axhline(y=0.529, color="blue",   linestyle="--", linewidth=1.2, label="Smoke GRPO (0.529)")
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Held-out Val Reward", fontsize=12)
    ax.set_title(f"Validation Reward Every {EVAL_EVERY} Steps (3 held-out contracts)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PLOTS_DIR / f"val_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved val_curve.{{png,pdf,svg}}")

# 3. KL divergence
if train_kls:
    kl_steps = [m["step"] for m in train_metrics if "kl" in m]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(kl_steps, train_kls, color="#d62728", linewidth=1.0, alpha=0.7, label="KL per step")
    ax.plot(kl_steps, rolling_avg(train_kls, window=20),
            color="#8c0000", linewidth=2.0, label="Rolling avg (20 steps)")
    ax.axhline(y=KL_BETA, color="black", linestyle=":", linewidth=1.2, label=f"KL beta ({KL_BETA})")
    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("KL Divergence", fontsize=12)
    ax.set_title("KL Divergence from SFT Reference — Full Run", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PLOTS_DIR / f"kl_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved kl_curve.{{png,pdf,svg}}")

# 4. Combined 2x2 summary panel
if train_rewards and val_means and train_kls:
    loss_steps = [m["step"] for m in train_metrics if "loss" in m]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle(f"GRPO Full Run Summary — {NUM_STEPS} Steps, 177 Training Contracts", fontsize=14)

    # Top-left: reward
    ax = axes[0, 0]
    ax.plot(train_steps, train_rewards, color="#aec6e8", linewidth=0.6, alpha=0.5)
    ax.plot(train_steps, rolling_avg(train_rewards, 20), color="#1f77b4", linewidth=2.0)
    ax.axhline(0.298, color="orange", linestyle="--", linewidth=1.0, label="SFT baseline")
    ax.set_title("Training Reward"); ax.set_xlabel("Step"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)

    # Top-right: val
    ax = axes[0, 1]
    ax.plot(val_steps, val_means, "o-", color="#2ca02c", linewidth=2.0, markersize=5)
    ax.axhline(0.298, color="orange", linestyle="--", linewidth=1.0, label="SFT baseline")
    ax.axhline(0.529, color="blue",   linestyle="--", linewidth=1.0, label="Smoke GRPO")
    ax.set_title(f"Val Reward (every {EVAL_EVERY} steps)"); ax.set_xlabel("Step"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)

    # Bottom-left: KL
    ax = axes[1, 0]
    ax.plot(kl_steps, train_kls, color="#d62728", linewidth=0.6, alpha=0.5)
    ax.plot(kl_steps, rolling_avg(train_kls, 20), color="#8c0000", linewidth=2.0)
    ax.set_title("KL Divergence"); ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3); ax.set_ylim(bottom=0)

    # Bottom-right: loss
    ax = axes[1, 1]
    ax.plot(loss_steps, train_losses, color="#9467bd", linewidth=0.6, alpha=0.5)
    ax.plot(loss_steps, rolling_avg(train_losses, 20), color="#4b0082", linewidth=2.0)
    ax.set_title("Policy Loss"); ax.set_xlabel("Step")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(PLOTS_DIR / f"summary_panel.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved summary_panel.{{png,pdf,svg}}")

# ── Final summary ────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FULL GRPO RUN COMPLETE")
print("=" * 60)
if train_rewards:
    print(f"  Steps logged    : {len(train_rewards)}")
    print(f"  Initial reward  : {train_rewards[0]:.4f}")
    print(f"  Peak reward     : {max(train_rewards):.4f}  (step {train_steps[train_rewards.index(max(train_rewards))]})")
    print(f"  Final reward    : {train_rewards[-1]:.4f}")
    print(f"  Mean reward     : {sum(train_rewards)/len(train_rewards):.4f}")
if train_kls:
    print(f"  Max KL          : {max(train_kls):.4f}")
    print(f"  Final KL        : {train_kls[-1]:.4f}")
if val_means:
    print(f"  Best val score  : {max(val_means):.4f}  (step {val_steps[val_means.index(max(val_means))]})")
    print(f"  Final val score : {final_val:.4f}")
print(f"  Post-SFT baseline: 0.2985")
print(f"  Smoke GRPO (20s) : 0.5289")
print()
print(f"  Plots   → {PLOTS_DIR}/")
print(f"  Logs    → {LOGS_DIR}/")
print(f"  Weights → {CKPT_DIR}/final")

summary = {
    "num_steps": NUM_STEPS,
    "num_train_examples": len(ds),
    "num_val_examples": len(val_records),
    "num_generations": NUM_GENERATIONS,
    "learning_rate": LEARNING_RATE,
    "kl_beta": KL_BETA,
    "initial_reward": train_rewards[0]  if train_rewards else None,
    "peak_reward":    max(train_rewards) if train_rewards else None,
    "final_reward":   train_rewards[-1]  if train_rewards else None,
    "mean_reward":    sum(train_rewards)/len(train_rewards) if train_rewards else None,
    "max_kl":         max(train_kls)     if train_kls     else None,
    "final_kl":       train_kls[-1]      if train_kls     else None,
    "best_val":       max(val_means)     if val_means     else None,
    "final_val":      final_val,
    "val_history":    list(zip(val_steps, val_means)),
    "baselines": {"post_sft": 0.2985, "smoke_grpo_20steps": 0.5289},
}
with open(OUTPUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"  Summary → {OUTPUT_DIR}/summary.json")
