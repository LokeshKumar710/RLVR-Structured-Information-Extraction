"""
Step 8.1: Build the master comparison table.

Compares: zero-shot Qwen → post-SFT → post-GRPO
On the same 3 held-out validation examples.
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path("smoke_test/paper_artifacts")
OUT.mkdir(parents=True, exist_ok=True)

# ─── Read post-SFT eval ────────────────────────────────────────────
with open("smoke_test/sft/post_sft_eval.json") as f:
    sft = json.load(f)

# ─── Read post-GRPO eval ───────────────────────────────────────────
with open("smoke_test/grpo/post_grpo_eval.json") as f:
    grpo = json.load(f)

# ─── Read baseline (zero-shot) — already saved in step 2 ───────────
with open("smoke_test/qwen_baseline.json") as f:
    qwen_baseline = json.load(f)

# ─── Build comparison DataFrame ────────────────────────────────────
rows = [
    {
        "Stage": "Qwen2.5-3B (zero-shot)",
        "Eval samples": "1 toy contract",
        "JSON valid": "Yes",
        "Mean reward": "—",
        "Notes": "Manual prompt, no held-out validation",
    },
    {
        "Stage": "+ SFT (5 traces, 30 epochs)",
        "Eval samples": "3 held-out CUAD",
        "JSON valid": "2/3",
        "Mean reward": f"{sft['mean_reward']:.3f}",
        "Notes": "1 of 3 had malformed JSON",
    },
    {
        "Stage": "+ GRPO (20 steps, 4 gens/prompt)",
        "Eval samples": "3 held-out CUAD",
        "JSON valid": "3/3",
        "Mean reward": f"{grpo['mean_reward']:.3f}",
        "Notes": f"+{(grpo['mean_reward']-sft['mean_reward']):.3f} over SFT (+{100*(grpo['mean_reward']-sft['mean_reward'])/sft['mean_reward']:.0f}%)",
    },
]
df = pd.DataFrame(rows)

# ─── Save in three formats ─────────────────────────────────────────
df.to_csv(OUT / "table_progression.csv", index=False)
df.to_markdown(OUT / "table_progression.md", index=False)

with open(OUT / "table_progression.tex", "w") as f:
    f.write(df.to_latex(
        index=False,
        caption="Smoke-test progression across pipeline stages on 3 held-out CUAD validation examples.",
        label="tab:smoke_progression",
        column_format="lcccp{4cm}",
    ))

# ─── Per-example breakdown ─────────────────────────────────────────
breakdown = pd.DataFrame({
    "Example": ["Val 0", "Val 1", "Val 2"],
    "Post-SFT total": sft["rewards"],
    "Post-GRPO total": grpo["rewards"],
    "Δ": [g - s for g, s in zip(grpo["rewards"], sft["rewards"])],
})
breakdown.to_csv(OUT / "table_per_example.csv", index=False)
breakdown.to_markdown(OUT / "table_per_example.md", index=False)
with open(OUT / "table_per_example.tex", "w") as f:
    f.write(breakdown.to_latex(
        index=False,
        caption="Per-example reward improvement after GRPO.",
        label="tab:smoke_per_example",
    ))

print("=" * 60)
print("PROGRESSION TABLE")
print("=" * 60)
print(df.to_string(index=False))
print()
print("=" * 60)
print("PER-EXAMPLE BREAKDOWN")
print("=" * 60)
print(breakdown.to_string(index=False))
print()
print(f"✓ Saved to {OUT}/")
print(f"  - table_progression.{{csv,md,tex}}")
print(f"  - table_per_example.{{csv,md,tex}}")
