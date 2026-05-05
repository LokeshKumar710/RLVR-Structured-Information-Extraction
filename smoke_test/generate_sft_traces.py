"""
Step 4: Generate SFT reasoning traces via OpenRouter.

For each of the first 5 smoke train examples, ask a frontier model to
produce a <think>...</think><answer>...</answer> trace explaining how
to derive the gold JSON from the source contract.
"""
import json
import os
import time
from pathlib import Path
from openai import OpenAI

# ─── Config ───────────────────────────────────────────────────────────
TRACE_MODEL = "anthropic/claude-sonnet-4"   # change if you prefer GPT-4o etc.
N_TRACES = 5
MAX_TOKENS = 4096
TEMPERATURE = 0.3   # low but not 0 — we want some natural variation across traces
INPUT_PATH = Path("data/cuad/processed/smoke_train.jsonl")
OUTPUT_DIR = Path("smoke_test/sft_traces")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Client setup (OpenAI SDK pointed at OpenRouter) ─────────────────
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)

# ─── Prompt template ─────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert at structured information extraction from legal contracts. \
Your job is to produce reasoning traces that explain how to extract a specified JSON \
from a source contract, step by step.

You will receive:
1. A source contract (the document)
2. A blank schema (the fields to extract)
3. The filled gold JSON (the correct answer)

Your task: produce a <think>...</think> block followed by an <answer>...</answer> block.

In the <think> block:
- Walk through each field in the schema, IN ORDER.
- For each field, describe what you're looking for.
- Quote or describe the relevant text from the source.
- State what value you'd extract.
- For empty fields, briefly explain why nothing applies.
- Keep reasoning concise — 1-3 sentences per field is enough.

In the <answer> block:
- Output the EXACT gold JSON, verbatim, no modifications.
- Do not wrap in markdown code fences.

Output format MUST be exactly:
<think>
...your reasoning...
</think>
<answer>
{...the JSON...}
</answer>

Do not add any other text, preamble, or explanation outside these tags."""

USER_PROMPT_TEMPLATE = """Source contract:
\"\"\"
{source}
\"\"\"

Blank schema (fields to extract):
{schema}

Filled gold JSON (the correct extraction):
{gold}

Now produce the reasoning trace explaining how to derive the gold JSON from the source."""


def load_examples(path, n):
    with open(path) as f:
        return [json.loads(line) for line in f][:n]


def generate_trace(example: dict) -> dict:
    """Generate one trace via OpenRouter."""
    schema_str = json.dumps(
        {k: "list of strings" for k in example["gold"].keys()},
        indent=2,
    )
    gold_str = json.dumps(example["gold"], indent=2)
    
    user_prompt = USER_PROMPT_TEMPLATE.format(
        source=example["source_text"][:8000],   # truncate to keep API cost bounded
        schema=schema_str,
        gold=gold_str,
    )
    
    start = time.time()
    response = client.chat.completions.create(
        model=TRACE_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        extra_headers={
            "HTTP-Referer": "https://github.com/grpo-verify",
            "X-Title": "GRPO-Verify SFT trace generation",
        },
    )
    elapsed = time.time() - start
    
    content = response.choices[0].message.content
    usage = response.usage
    
    return {
        "example_id": example["id"],
        "trace": content,
        "model": TRACE_MODEL,
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "elapsed_seconds": round(elapsed, 2),
    }


def validate_trace(trace_text: str) -> tuple[bool, str]:
    """Quick validation: does it have the required tags?"""
    has_think_open = "<think>" in trace_text
    has_think_close = "</think>" in trace_text
    has_answer_open = "<answer>" in trace_text
    has_answer_close = "</answer>" in trace_text
    
    if not all([has_think_open, has_think_close, has_answer_open, has_answer_close]):
        return False, "Missing tags"
    
    # Try to extract and parse the answer JSON
    try:
        ans_start = trace_text.find("<answer>") + len("<answer>")
        ans_end = trace_text.find("</answer>")
        ans_json = trace_text[ans_start:ans_end].strip()
        # Strip code fences if model added them despite instructions
        if ans_json.startswith("```"):
            ans_json = ans_json.split("```")[1]
            if ans_json.startswith("json"):
                ans_json = ans_json[4:]
            ans_json = ans_json.strip()
        json.loads(ans_json)
        return True, "OK"
    except Exception as e:
        return False, f"Answer not valid JSON: {e}"


def main():
    examples = load_examples(INPUT_PATH, N_TRACES)
    print(f"Generating {len(examples)} SFT traces using {TRACE_MODEL}...")
    print("=" * 60)
    
    all_traces = []
    total_input_tokens = 0
    total_output_tokens = 0
    
    for i, ex in enumerate(examples):
        print(f"\n[{i+1}/{len(examples)}] {ex['id'][:60]}...")
        try:
            trace = generate_trace(ex)
            valid, msg = validate_trace(trace["trace"])
            trace["valid"] = valid
            trace["validation_msg"] = msg
            
            print(f"  ✓ Generated in {trace['elapsed_seconds']}s")
            print(f"    Input tokens:  {trace['input_tokens']}")
            print(f"    Output tokens: {trace['output_tokens']}")
            print(f"    Validation:    {msg}")
            
            total_input_tokens += trace['input_tokens']
            total_output_tokens += trace['output_tokens']
            
            # Save individual trace
            out_path = OUTPUT_DIR / f"trace_{i:02d}.json"
            with open(out_path, "w") as f:
                json.dump(trace, f, indent=2)
            
            # Also save SFT-ready format (just prompt + completion)
            sft_record = {
                "example_id": ex["id"],
                "source_text": ex["source_text"],
                "schema": ex["schema"],
                "gold": ex["gold"],
                "completion": trace["trace"],
            }
            all_traces.append(sft_record)
            
        except Exception as e:
            print(f"  ✗ ERROR: {e}")
            continue
    
    # Save combined SFT dataset
    with open(OUTPUT_DIR / "sft_dataset.jsonl", "w") as f:
        for record in all_traces:
            f.write(json.dumps(record) + "\n")
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Traces generated:      {len(all_traces)}/{len(examples)}")
    print(f"Total input tokens:    {total_input_tokens:,}")
    print(f"Total output tokens:   {total_output_tokens:,}")
    print(f"Estimated cost:        $~{(total_input_tokens * 3 + total_output_tokens * 15) / 1e6:.3f}")
    print(f"  (using Sonnet pricing $3/M in, $15/M out as a rough proxy)")
    print(f"\n✓ Individual traces in:    {OUTPUT_DIR}/trace_*.json")
    print(f"✓ Combined SFT dataset in: {OUTPUT_DIR}/sft_dataset.jsonl")


if __name__ == "__main__":
    main()
