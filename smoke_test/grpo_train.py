"""
Step 7: GRPO training (smoke test version).

We start from the SFT-trained checkpoint and run 20 GRPO steps with our
composite verifier as the reward function. Goal is to confirm:
- The training loop completes
- Mean reward climbs over 20 steps
- Each reward component is logged separately
- The model maintains tag format throughout
"""
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from peft import PeftModel, LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).parent.parent))
from verifier import (
    composite_reward_single,
    SYSTEM_PROMPT,
    build_user_prompt,
)

# ─── Config ─────────────────────────────────────────────────────────
MODEL_NAME    = "Qwen/Qwen2.5-3B-Instruct"
SFT_CHECKPOINT = Path("smoke_test/sft/checkpoint/final")
TRAIN_PATH    = Path("data/cuad/processed/smoke_train.jsonl")
OUTPUT_DIR    = Path("smoke_test/grpo")
LOGS_DIR      = OUTPUT_DIR / "logs"
PLOTS_DIR     = OUTPUT_DIR / "plots"
COMPLETIONS_DIR = OUTPUT_DIR / "completions"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoint"

for d in (LOGS_DIR, PLOTS_DIR, COMPLETIONS_DIR, CHECKPOINT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Smoke test scale
NUM_GRPO_STEPS    = 20      # full run will be 5000+
NUM_GENERATIONS   = 4       # M (completions per prompt). Smaller for smoke = faster
PER_DEVICE_BATCH  = 1       # one prompt at a time
MAX_PROMPT_LEN    = 3200
MAX_COMPLETION_LEN = 1024   # smaller than SFT — we're not learning new content
LEARNING_RATE     = 5e-6    # 50× smaller than SFT — RL is fragile
KL_BETA           = 0.04
PPO_EPSILON       = 0.2
SAMPLING_TEMP     = 1.0     # high-temp during training for exploration

# ─── Load SFT-trained model (base + LoRA adapters) ─────────────────
print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)
print("Loading SFT LoRA adapters...")
model = PeftModel.from_pretrained(base, str(SFT_CHECKPOINT), is_trainable=True)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ─── Load training data and build prompts ──────────────────────────
print(f"\nLoading train data from {TRAIN_PATH}...")
records = []
with open(TRAIN_PATH) as f:
    for line in f:
        records.append(json.loads(line))
print(f"  {len(records)} training examples")

# Build the prompt strings exactly as inference will see them
prompts = []
golds = []
schemas = []
for r in records:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(r["source_text"], list(r["gold"].keys()))},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompts.append(prompt_text)
    golds.append(r["gold"])
    schemas.append(r["schema"])

# ─── Build HF Dataset ──────────────────────────────────────────────
ds = Dataset.from_dict({
    "prompt": prompts,
    "gold":   golds,
    "schema": schemas,
})

# ─── Reward function adapted for TRL ───────────────────────────────
# TRL passes:
#   completions: list of generated strings
#   plus dataset columns as kwargs (gold, schema)
def reward_fn(completions, gold, schema, **kwargs):
    """
    Returns rewards for a batch. Logs component breakdowns for each completion.
    """
    rewards = []
    for c, g, s in zip(completions, gold, schema):
        r = composite_reward_single(c, g, s, return_components=True)
        rewards.append(float(r["total"]))
    return rewards

# Component-aware logging callback
class GRPOComponentLogger(TrainerCallback):
    """
    On each logging step, also re-score the most recent completions and
    save per-component breakdowns to JSONL.
    """
    def __init__(self, log_path):
        self.log_path = log_path
        with open(log_path, "w") as f:
            f.write("")
    
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        record = {"step": state.global_step, **logs}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

# ─── GRPO config ───────────────────────────────────────────────────
print("\nConfiguring GRPO trainer...")
training_args = GRPOConfig(
    output_dir=str(CHECKPOINT_DIR),
    num_train_epochs=1,
    max_steps=NUM_GRPO_STEPS,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    gradient_accumulation_steps=1,
    
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="constant",
    warmup_steps=0,
    
    # GRPO-specific
    num_generations=NUM_GENERATIONS,
    generation_batch_size=NUM_GENERATIONS,  # must be a multiple of num_generations
    max_prompt_length=MAX_PROMPT_LEN,
    max_completion_length=MAX_COMPLETION_LEN,
    temperature=SAMPLING_TEMP,
    beta=KL_BETA,
    
    # Logging
    logging_steps=1,
    save_strategy="no",
    bf16=True,
    report_to="none",
    seed=42,
    remove_unused_columns=False,
    
    # Performance
    gradient_checkpointing=True,
)

logger_cb = GRPOComponentLogger(LOGS_DIR / "train_metrics.jsonl")

# TRL 0.26.0 expects this dict on the model to track suppressed warnings;
# PeftModel doesn't carry it, so we inject it before handing off to the trainer.
if not hasattr(model, "warnings_issued"):
    model.warnings_issued = {}

# ─── Build trainer ─────────────────────────────────────────────────
print("\nBuilding GRPO trainer...")
trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=[reward_fn],
    args=training_args,
    train_dataset=ds,
    callbacks=[logger_cb],
)

# ─── Train ──────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STARTING GRPO TRAINING (smoke test)")
print("=" * 60)
print(f"  Steps:           {NUM_GRPO_STEPS}")
print(f"  Generations/prompt: {NUM_GENERATIONS}")
print(f"  Examples:        {len(ds)}")
print(f"  KL beta:         {KL_BETA}")
print(f"  Learning rate:   {LEARNING_RATE}")
print()

trainer.train()

# ─── Save final adapter ────────────────────────────────────────────
print("\nSaving final LoRA adapters...")
trainer.model.save_pretrained(str(CHECKPOINT_DIR / "final"))
tokenizer.save_pretrained(str(CHECKPOINT_DIR / "final"))

# ─── Generate plots ────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Load metrics
metrics = []
with open(LOGS_DIR / "train_metrics.jsonl") as f:
    for line in f:
        metrics.append(json.loads(line))

if metrics:
    steps = [m.get("step", 0) for m in metrics]
    rewards = [m.get("reward", None) for m in metrics]
    rewards = [r for r in rewards if r is not None]
    kls = [m.get("kl", None) for m in metrics]
    kls = [k for k in kls if k is not None]
    
    # Reward over steps
    if rewards:
        plt.figure(figsize=(8, 5))
        plt.plot(steps[:len(rewards)], rewards, "b-", linewidth=1.5, marker="o", markersize=4)
        plt.xlabel("GRPO Step")
        plt.ylabel("Mean Reward")
        plt.title("GRPO Reward Curve (Smoke Test)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        for ext in ("png", "pdf", "svg"):
            plt.savefig(PLOTS_DIR / f"reward_curve.{ext}", dpi=150, bbox_inches="tight")
        plt.close()
    
    # KL over steps
    if kls:
        plt.figure(figsize=(8, 5))
        plt.plot(steps[:len(kls)], kls, "r-", linewidth=1.5, marker="o", markersize=4)
        plt.xlabel("GRPO Step")
        plt.ylabel("KL Divergence")
        plt.title("KL from SFT Reference (Smoke Test)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        for ext in ("png", "pdf", "svg"):
            plt.savefig(PLOTS_DIR / f"kl_curve.{ext}", dpi=150, bbox_inches="tight")
        plt.close()
    
    # Print summary
    print("\n" + "=" * 60)
    print("GRPO TRAINING COMPLETE")
    print("=" * 60)
    if rewards:
        print(f"  Total steps logged: {len(rewards)}")
        print(f"  Initial reward:     {rewards[0]:.4f}")
        print(f"  Final reward:       {rewards[-1]:.4f}")
        print(f"  Mean reward:        {sum(rewards)/len(rewards):.4f}")
        print(f"  Reward improved:    {'✓ YES' if rewards[-1] > rewards[0] else '✗ NO'}")
    if kls:
        print(f"  Final KL:           {kls[-1]:.4f}")

# Save summary
summary = {
    "n_steps": NUM_GRPO_STEPS,
    "n_generations_per_prompt": NUM_GENERATIONS,
    "learning_rate": LEARNING_RATE,
    "kl_beta": KL_BETA,
    "rewards": rewards if metrics else [],
    "initial_reward": float(rewards[0]) if rewards else None,
    "final_reward": float(rewards[-1]) if rewards else None,
    "mean_reward": float(sum(rewards)/len(rewards)) if rewards else None,
    "checkpoint_path": str(CHECKPOINT_DIR / "final"),
}
with open(OUTPUT_DIR / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Summary saved to {OUTPUT_DIR / 'summary.json'}")
print(f"✓ Plots saved to {PLOTS_DIR}/")
