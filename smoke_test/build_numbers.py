"""
Step 8.2: Build the master numbers.json — single source of truth for every
cited value. Eliminates the worst paper-writing bug: drift between text and data.
"""
import json
from pathlib import Path

# Read all the source data
with open("smoke_test/sft/post_sft_eval.json") as f:
    sft = json.load(f)
with open("smoke_test/grpo/post_grpo_eval.json") as f:
    grpo = json.load(f)
with open("smoke_test/grpo/summary.json") as f:
    grpo_summary = json.load(f)
with open("smoke_test/sft/summary.json") as f:
    sft_summary = json.load(f)

numbers = {
    # === Setup ===
    "model_name": "Qwen2.5-3B-Instruct",
    "model_params_billions": 3.09,
    "model_dtype": "bfloat16",
    "gpu": "A100-80GB",
    
    # === Dataset ===
    "benchmark": "CUAD",
    "n_categories_used": 10,
    "smoke_train_size": 15,
    "smoke_val_size": 3,
    "smoke_test_size": 2,
    
    # === SFT ===
    "sft_n_traces": 5,
    "sft_trace_generator": "anthropic/claude-sonnet-4 via OpenRouter",
    "sft_trace_cost_usd": 0.097,
    "sft_n_epochs": 30,
    "sft_total_steps": sft_summary.get("total_steps"),
    "sft_initial_loss": sft_summary.get("initial_loss"),
    "sft_final_loss": sft_summary.get("final_loss"),
    "sft_lora_rank": sft_summary.get("lora_rank"),
    
    # === GRPO ===
    "grpo_n_steps": 20,
    "grpo_n_generations_per_prompt": 4,
    "grpo_learning_rate": 5e-6,
    "grpo_kl_beta": 0.04,
    "grpo_train_runtime_seconds": 261,
    "grpo_seconds_per_step": 13.07,
    "grpo_kl_max": 0.39,
    "grpo_kl_final": 0.064,
    "grpo_n_negative_loss_steps": 10,
    "grpo_n_total_steps": 20,
    
    # === Headline results ===
    "post_sft_mean_reward":  sft["mean_reward"],
    "post_grpo_mean_reward": grpo["mean_reward"],
    "absolute_improvement":   grpo["mean_reward"] - sft["mean_reward"],
    "relative_improvement_pct": round(100 * (grpo["mean_reward"] - sft["mean_reward"]) / sft["mean_reward"], 1),
    
    # === Per-example results ===
    "post_sft_rewards":  sft["rewards"],
    "post_grpo_rewards": grpo["rewards"],
    
    # === The hero example (Val 2) ===
    "val2_post_sft":  sft["rewards"][2],
    "val2_post_grpo": grpo["rewards"][2],
    "val2_improvement": grpo["rewards"][2] - sft["rewards"][2],
    
    # === Verifier ===
    "verifier_components": ["schema_reward", "field_f1_reward"],
    "verifier_weight_schema": 0.20,
    "verifier_weight_f1": 0.80,
    "verifier_n_sentinel_tests": 10,
    "verifier_sentinel_pass_rate": "10/10",
}

OUT = Path("smoke_test/paper_artifacts/numbers.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w") as f:
    json.dump(numbers, f, indent=2)

print("=" * 60)
print("MASTER NUMBERS FILE")
print("=" * 60)
print(json.dumps(numbers, indent=2))
print()
print(f"✓ Saved to {OUT}")
