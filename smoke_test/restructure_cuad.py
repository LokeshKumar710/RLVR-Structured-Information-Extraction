"""
Step 3.2: Restructure CUAD-QA into structured-extraction format.

CUAD-QA gives us:  (contract, single_question, answer_spans)
We want:           (contract, schema_with_categories, gold_json)
"""
import json
import re
from collections import defaultdict
from datasets import load_dataset
from pathlib import Path

OUTPUT_DIR = Path("data/cuad/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# How many clause categories to include per extraction example.
# Using all 41 makes the schema huge; we'll start with a curated subset.
CATEGORIES_TO_USE = [
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Renewal Term",
    "Notice Period To Terminate Renewal",
    "Governing Law",
    "Anti-Assignment",
    "Termination For Convenience",
]

def extract_category(question: str) -> str:
    """Pull the clause category out of CUAD's question template."""
    # Format: 'Highlight the parts (if any) of this contract related to "X" that should be reviewed...'
    m = re.search(r'related to "([^"]+)"', question)
    if m:
        return m.group(1).strip()
    return question.strip()

def main():
    print("Loading CUAD-QA...")
    ds = load_dataset("theatticusproject/cuad-qa", trust_remote_code=True)
    
    # Group by contract (using `title` as the contract identifier)
    print("Grouping by contract...")
    by_contract_train = defaultdict(dict)
    for ex in ds["train"]:
        cat = extract_category(ex["question"])
        if cat not in CATEGORIES_TO_USE:
            continue
        contract_id = ex["title"]
        if contract_id not in by_contract_train:
            by_contract_train[contract_id] = {
                "id": contract_id,
                "context": ex["context"],
                "categories": {},
            }
        # Use the answer spans for this category
        spans = ex["answers"]["text"]
        by_contract_train[contract_id]["categories"][cat] = spans
    
    by_contract_test = defaultdict(dict)
    for ex in ds["test"]:
        cat = extract_category(ex["question"])
        if cat not in CATEGORIES_TO_USE:
            continue
        contract_id = ex["title"]
        if contract_id not in by_contract_test:
            by_contract_test[contract_id] = {
                "id": contract_id,
                "context": ex["context"],
                "categories": {},
            }
        spans = ex["answers"]["text"]
        by_contract_test[contract_id]["categories"][cat] = spans
    
    print(f"  Train contracts: {len(by_contract_train)}")
    print(f"  Test contracts:  {len(by_contract_test)}")
    
    # Define our schema (the same for every example)
    SCHEMA = {
        "type": "object",
        "properties": {
            cat: {
                "type": "array",
                "items": {"type": "string"},
                "description": f"Verbatim spans from the contract relevant to '{cat}'. Empty list if not present.",
            }
            for cat in CATEGORIES_TO_USE
        },
        "required": CATEGORIES_TO_USE,
    }
    
    # Build extraction examples
    def build_examples(by_contract):
        examples = []
        for contract_id, data in by_contract.items():
            # Skip if context is too long for our smoke test (keep it manageable)
            if len(data["context"]) > 30000:
                continue
            
            # Build gold JSON from the categories
            gold = {cat: data["categories"].get(cat, []) for cat in CATEGORIES_TO_USE}
            
            example = {
                "id": contract_id,
                "source_text": data["context"],
                "schema": SCHEMA,
                "gold": gold,
                "n_populated_fields": sum(1 for v in gold.values() if v),
                "context_length": len(data["context"]),
            }
            examples.append(example)
        return examples
    
    train_examples = build_examples(by_contract_train)
    test_examples = build_examples(by_contract_test)
    
    print(f"\n  After length filter (<=30K chars):")
    print(f"  Train extraction examples: {len(train_examples)}")
    print(f"  Test extraction examples:  {len(test_examples)}")
    
    # Save full datasets
    with open(OUTPUT_DIR / "train_full.jsonl", "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex) + "\n")
    
    with open(OUTPUT_DIR / "test_full.jsonl", "w") as f:
        for ex in test_examples:
            f.write(json.dumps(ex) + "\n")
    
    # Print one example to verify structure
    print("\n" + "=" * 60)
    print("SAMPLE EXTRACTION EXAMPLE")
    print("=" * 60)
    sample = train_examples[0]
    print(f"id:               {sample['id']}")
    print(f"context_length:   {sample['context_length']} chars")
    print(f"n_populated:      {sample['n_populated_fields']}/{len(CATEGORIES_TO_USE)}")
    print(f"\nGold JSON:")
    print(json.dumps(sample["gold"], indent=2)[:1000] + "...")
    
    # Save summary
    summary = {
        "categories": CATEGORIES_TO_USE,
        "n_categories": len(CATEGORIES_TO_USE),
        "schema": SCHEMA,
        "train_size": len(train_examples),
        "test_size": len(test_examples),
        "context_length_stats": {
            "min": min(ex["context_length"] for ex in train_examples),
            "max": max(ex["context_length"] for ex in train_examples),
            "mean": sum(ex["context_length"] for ex in train_examples) / len(train_examples),
        },
    }
    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✓ Saved to {OUTPUT_DIR}/")
    print(f"  - train_full.jsonl ({len(train_examples)} examples)")
    print(f"  - test_full.jsonl  ({len(test_examples)} examples)")
    print(f"  - summary.json")

if __name__ == "__main__":
    main()
