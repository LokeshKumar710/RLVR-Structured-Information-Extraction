"""
Evaluate the best GRPO checkpoint on the 61-example held-out test set.

Outputs:
  full_run/grpo/test_eval.json        — per-example breakdown + aggregate stats
  full_run/grpo/test_eval_summary.json — clean numbers for the paper
"""
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from verifier import composite_reward_single, SYSTEM_PROMPT, build_user_prompt

# ── Config ────────────────────────────────────────────────────────────────
MODEL_NAME  = "Qwen/Qwen2.5-3B-Instruct"
CKPT_DIR    = ROOT / "full_run/grpo/checkpoints/final"
TEST_PATH   = ROOT / "data/cuad/processed/test_full.jsonl"
OUT_DIR     = ROOT / "full_run/grpo"
MAX_NEW_TOK = 1024
TEMPERATURE = 0.1   # near-greedy for eval
BATCH_SIZE  = 1     # one at a time to keep memory stable

# ── Load model ────────────────────────────────────────────────────────────
print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.bfloat16, device_map="cuda"
)
print(f"Loading GRPO checkpoint from {CKPT_DIR}...")
model = PeftModel.from_pretrained(base, str(CKPT_DIR), is_trainable=False)
model.eval()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ── Load test data ────────────────────────────────────────────────────────
print(f"\nLoading test data from {TEST_PATH}...")
records = []
with open(TEST_PATH) as f:
    for line in f:
        records.append(json.loads(line))
print(f"  {len(records)} test examples")

# Also load SFT checkpoint for side-by-side comparison
SFT_CKPT = ROOT / "smoke_test/sft/checkpoint/final"
sft_available = SFT_CKPT.exists()
if sft_available:
    print(f"\nAlso found SFT checkpoint at {SFT_CKPT} — will score SFT outputs too")

# ── Generate + score ──────────────────────────────────────────────────────
def generate_completion(mdl, tok, record):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": build_user_prompt(
            record["source_text"], list(record["gold"].keys())
        )},
    ]
    prompt = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=3200).to("cuda")
    with torch.no_grad():
        out = mdl.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOK,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
            pad_token_id=tok.eos_token_id,
        )
    completion = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return completion

print("\n" + "=" * 60)
print("EVALUATING GRPO FINAL CHECKPOINT ON TEST SET")
print("=" * 60)

results = []
t0 = time.time()

for i, rec in enumerate(records):
    completion = generate_completion(model, tokenizer, rec)
    scores = composite_reward_single(
        completion,
        rec["gold"],
        rec["schema"],
        source_text=rec["source_text"],
        return_components=True,
    )
    results.append({
        "id": rec.get("id", i),
        "context_length": rec.get("context_length", 0),
        "n_populated_fields": rec.get("n_populated_fields", 0),
        "total":             scores["total"],
        "f1":                scores["f1"],
        "coverage":          scores["coverage"],
        "schema":            scores["schema"],
        "format_gate":       scores["format_gate"],
        "anti_empty_gate":   scores["anti_empty_gate"],
        "hallucination":     scores["hallucination_penalty"],
        "has_tags":          scores["has_tags"],
        "json_parses":       scores["json_parses"],
        "schema_valid":      scores["schema_valid"],
        "completion_len":    len(completion),
    })

    elapsed = time.time() - t0
    eta = (elapsed / (i + 1)) * (len(records) - i - 1)
    print(f"  [{i+1:2d}/{len(records)}] id={rec.get('id',i)!r:30s}  "
          f"reward={scores['total']:.4f}  f1={scores['f1']:.4f}  "
          f"ETA {eta:.0f}s")

# ── Aggregate stats ────────────────────────────────────────────────────────
totals  = [r["total"]   for r in results]
f1s     = [r["f1"]      for r in results]
covs    = [r["coverage"] for r in results]
fmt_ok  = sum(1 for r in results if r["format_gate"] == 1.0)
parse_ok = sum(1 for r in results if r["json_parses"])
schema_ok = sum(1 for r in results if r["schema_valid"])

mean_r  = sum(totals) / len(totals)
mean_f1 = sum(f1s) / len(f1s)
mean_cov = sum(covs) / len(covs)

# Improvement over SFT baseline (from paper_artifacts)
SFT_BASELINE = 0.2985
improvement_pct = (mean_r - SFT_BASELINE) / SFT_BASELINE * 100

print("\n" + "=" * 60)
print("TEST SET RESULTS  (n=61 held-out contracts)")
print("=" * 60)
print(f"  Mean composite reward : {mean_r:.4f}")
print(f"  Mean token F1         : {mean_f1:.4f}")
print(f"  Mean coverage         : {mean_cov:.4f}")
print(f"  Format gate pass rate : {fmt_ok}/{len(results)} ({fmt_ok/len(results)*100:.1f}%)")
print(f"  JSON parse rate       : {parse_ok}/{len(results)} ({parse_ok/len(results)*100:.1f}%)")
print(f"  Schema valid rate     : {schema_ok}/{len(results)} ({schema_ok/len(results)*100:.1f}%)")
print(f"\n  vs SFT baseline (0.2985): {improvement_pct:+.1f}%")
print(f"  vs smoke GRPO  (0.5289):  {(mean_r-0.5289)/0.5289*100:+.1f}%")

# ── Save outputs ──────────────────────────────────────────────────────────
out_detail = OUT_DIR / "test_eval.json"
with open(out_detail, "w") as f:
    json.dump({"results": results, "n": len(results)}, f, indent=2)

summary = {
    "checkpoint":           str(CKPT_DIR),
    "n_test_examples":      len(results),
    "mean_composite":       round(mean_r, 4),
    "mean_f1":              round(mean_f1, 4),
    "mean_coverage":        round(mean_cov, 4),
    "format_pass_rate":     round(fmt_ok / len(results), 4),
    "json_parse_rate":      round(parse_ok / len(results), 4),
    "schema_valid_rate":    round(schema_ok / len(results), 4),
    "min_reward":           round(min(totals), 4),
    "max_reward":           round(max(totals), 4),
    "baselines": {
        "sft":         0.2985,
        "smoke_grpo":  0.5289,
        "full_grpo_best_val": 0.6016,
    },
    "vs_sft_pct":           round(improvement_pct, 1),
    "total_seconds":        round(time.time() - t0, 1),
}
out_summary = OUT_DIR / "test_eval_summary.json"
with open(out_summary, "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Per-example breakdown → {out_detail}")
print(f"✓ Summary numbers       → {out_summary}")
