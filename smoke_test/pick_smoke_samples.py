"""
Step 3.3: Pick 20 representative samples for the smoke test.
We want: 15 train / 3 val / 2 test.
Selection criteria: medium-length contracts with diverse field-population patterns.
"""
import json
import random
from pathlib import Path

random.seed(42)  # reproducibility

INPUT_TRAIN = Path("data/cuad/processed/train_full.jsonl")
INPUT_TEST = Path("data/cuad/processed/test_full.jsonl")
OUTPUT_DIR = Path("data/cuad/processed")

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

def main():
    train_full = load_jsonl(INPUT_TRAIN)
    test_full = load_jsonl(INPUT_TEST)
    
    # Filter: medium length (3K-15K chars) for the smoke test
    # so generations finish quickly. Lowered min from 5K to 3K to widen the pool.
    def medium_length(ex):
        return 3000 <= ex["context_length"] <= 15000
    
    train_med = [ex for ex in train_full if medium_length(ex)]
    test_med = [ex for ex in test_full if medium_length(ex)]
    
    print(f"Medium-length train pool: {len(train_med)}")
    print(f"Medium-length test pool:  {len(test_med)}")
    
    # If pools are too small, fall back to length-sorted ordering (shortest first)
    if len(train_med) < 18:
        print("Train pool too small, using shortest contracts available")
        train_med = sorted(train_full, key=lambda ex: ex["context_length"])[:30]
    if len(test_med) < 2:
        print("Test pool too small, using shortest contracts available")
        test_med = sorted(test_full, key=lambda ex: ex["context_length"])[:5]
    
    # Shuffle and pick
    random.shuffle(train_med)
    random.shuffle(test_med)
    
    smoke_train = train_med[:15]
    smoke_val   = train_med[15:18]
    smoke_test  = test_med[:2]
    
    # Save
    def save_jsonl(examples, path):
        with open(path, "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
    
    save_jsonl(smoke_train, OUTPUT_DIR / "smoke_train.jsonl")
    save_jsonl(smoke_val,   OUTPUT_DIR / "smoke_val.jsonl")
    save_jsonl(smoke_test,  OUTPUT_DIR / "smoke_test.jsonl")
    
    # Summary stats
    print("\n" + "=" * 60)
    print("SMOKE TEST SPLIT")
    print("=" * 60)
    for name, examples in [("train", smoke_train), ("val", smoke_val), ("test", smoke_test)]:
        ctxs = [ex["context_length"] for ex in examples]
        pops = [ex["n_populated_fields"] for ex in examples]
        print(f"  {name}: {len(examples)} examples")
        print(f"    context length: min={min(ctxs)}, max={max(ctxs)}, mean={sum(ctxs)/len(ctxs):.0f}")
        print(f"    populated fields: min={min(pops)}, max={max(pops)}, mean={sum(pops)/len(pops):.1f}")
    
    print(f"\n✓ Saved smoke splits to {OUTPUT_DIR}/")
    print(f"  - smoke_train.jsonl (15 examples)")
    print(f"  - smoke_val.jsonl   (3 examples)")
    print(f"  - smoke_test.jsonl  (2 examples)")

if __name__ == "__main__":
    main()
