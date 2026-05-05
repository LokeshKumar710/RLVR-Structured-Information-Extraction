"""
Step 3.1: Download CUAD and inspect its structure.
"""
import json
from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = Path("data/cuad/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading CUAD from Hugging Face...")
print("Dataset: theatticusproject/cuad-qa")
print()

# CUAD-QA is the SQuAD-style version: each example is a (contract, question, answer)
ds = load_dataset("theatticusproject/cuad-qa", trust_remote_code=True)

print("=" * 60)
print("CUAD STRUCTURE")
print("=" * 60)
print(f"Splits: {list(ds.keys())}")
for split_name, split in ds.items():
    print(f"  {split_name}: {len(split)} examples")

# Inspect one example
print("\n" + "=" * 60)
print("FIRST EXAMPLE STRUCTURE")
print("=" * 60)
sample = ds["train"][0]
for key, value in sample.items():
    if isinstance(value, str):
        preview = value[:200] + "..." if len(value) > 200 else value
        print(f"  {key} (str, len={len(value)}): {preview}")
    elif isinstance(value, dict):
        print(f"  {key} (dict): {value}")
    else:
        print(f"  {key}: {value}")

# Get unique question types (which become our clause categories)
questions = set()
for example in ds["train"]:
    q = example["question"]
    # Strip the "Highlight the parts..." prefix if present
    if "related to" in q:
        q = q.split("related to")[-1].strip().rstrip("?").strip()
        q = q.split("\"")[1] if "\"" in q else q
    questions.add(q.strip())

print("\n" + "=" * 60)
print(f"UNIQUE CLAUSE CATEGORIES: {len(questions)}")
print("=" * 60)
for q in sorted(questions)[:15]:
    print(f"  - {q}")
print(f"  ... and {len(questions) - 15} more")

# Save raw structure summary
summary = {
    "splits": {name: len(split) for name, split in ds.items()},
    "fields": list(sample.keys()),
    "first_example_preview": {
        k: (v[:300] if isinstance(v, str) else str(v)[:300])
        for k, v in sample.items()
    },
    "n_unique_categories": len(questions),
    "categories_preview": sorted(questions)[:10],
}
with open(OUTPUT_DIR / "structure_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Structure saved to {OUTPUT_DIR}/structure_summary.json")
print(f"✓ Dataset cached at ~/.cache/huggingface/datasets/")
