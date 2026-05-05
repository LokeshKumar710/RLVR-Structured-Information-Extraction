"""
Normalize SFT traces so every completion strictly starts with <think>
and ends with </answer>.

This catches cases where the trace generator produced inconsistent
opening/closing patterns that confuse SFT.
"""
import json
import re
from pathlib import Path

INPUT  = Path("smoke_test/sft_traces/sft_dataset.jsonl")
OUTPUT = Path("smoke_test/sft_traces/sft_dataset_normalized.jsonl")

THINK_RE  = re.compile(r"<think>(.*?)</think>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def normalize(completion: str, gold: dict) -> str:
    """Force completion into <think>...</think>\n<answer>...</answer> format."""
    # Extract the think content
    think_match = THINK_RE.search(completion)
    answer_match = ANSWER_RE.search(completion)
    
    if think_match:
        think_content = think_match.group(1).strip()
    else:
        # Fallback: use everything before the JSON as reasoning
        json_start = completion.find("{")
        if json_start > 0:
            think_content = completion[:json_start].strip()
        else:
            think_content = "Walking through each field in the schema."
    
    if answer_match:
        answer_content = answer_match.group(1).strip()
        # Strip code fences
        if answer_content.startswith("```"):
            answer_content = answer_content.split("```")[1]
            if answer_content.startswith("json"):
                answer_content = answer_content[4:]
            answer_content = answer_content.strip()
        # Verify it parses; if not, fall back to gold
        try:
            json.loads(answer_content)
        except Exception:
            answer_content = json.dumps(gold, indent=2)
    else:
        # No answer block — use gold
        answer_content = json.dumps(gold, indent=2)
    
    # Reassemble in the exact format we want
    return f"<think>\n{think_content}\n</think>\n<answer>\n{answer_content}\n</answer>"


def main():
    with open(INPUT) as f, open(OUTPUT, "w") as out:
        for i, line in enumerate(f):
            record = json.loads(line)
            old_completion = record["completion"]
            new_completion = normalize(old_completion, record["gold"])
            
            print(f"Trace {i}:")
            print(f"  OLD start: {repr(old_completion[:60])}")
            print(f"  NEW start: {repr(new_completion[:60])}")
            print(f"  OLD end:   {repr(old_completion[-60:])}")
            print(f"  NEW end:   {repr(new_completion[-60:])}")
            
            # Validate the normalized version
            assert new_completion.startswith("<think>"), f"trace {i} doesn't start with <think>"
            assert new_completion.endswith("</answer>"), f"trace {i} doesn't end with </answer>"
            try:
                ans_match = ANSWER_RE.search(new_completion)
                json.loads(ans_match.group(1).strip())
            except Exception as e:
                raise ValueError(f"trace {i} answer doesn't parse: {e}")
            
            record["completion"] = new_completion
            out.write(json.dumps(record) + "\n")
            print(f"  ✓ Validated")
            print()
    
    print(f"✓ Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
