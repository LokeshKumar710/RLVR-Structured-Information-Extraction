"""
Step 2.2: Zero-shot Qwen2.5-3B-Instruct on a structured extraction task.
Establishes the 'before training' baseline.
"""
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# A representative CUAD-style extraction task
SAMPLE_CONTRACT = """
SERVICE AGREEMENT

This Service Agreement ("Agreement") is entered into as of June 15, 2024,
by and between BirchTree Capital LLC, a Delaware limited liability company
("Provider"), and Globex Industries Inc., a New York corporation ("Client").

1. Term. This Agreement shall commence on the Effective Date and continue
for an initial term of two (2) years, unless terminated earlier in accordance
with the provisions herein.

2. Termination. Either party may terminate this Agreement upon thirty (30)
days written notice to the other party for any reason or no reason.

3. Governing Law. This Agreement shall be governed by and construed in
accordance with the laws of the State of New York, without regard to its
conflict of laws principles.
"""

EXTRACTION_PROMPT = """You are an expert at extracting structured information from legal contracts.

Given the contract below, extract the following fields and respond with valid JSON:
- effective_date (string, ISO format if possible)
- provider_name (string)
- client_name (string)
- term_length (string, e.g., "2 years")
- termination_notice_days (integer)
- governing_law (string, the jurisdiction)

Contract:
\"\"\"
{contract}
\"\"\"

Respond with ONLY a JSON object, no other text."""

def main():
    print("Loading Qwen2.5-3B-Instruct...")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    print(f"GPU memory after load: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    
    # Build the prompt using Qwen's chat template
    prompt = EXTRACTION_PROMPT.format(contract=SAMPLE_CONTRACT.strip())
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    print("\n" + "=" * 60)
    print("ZERO-SHOT EXTRACTION TEST")
    print("=" * 60)
    
    inputs = tok(text, return_tensors="pt").to("cuda")
    print(f"Input tokens: {inputs.input_ids.shape[1]}")
    
    # Generate
    start = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,             # greedy for reproducibility
            pad_token_id=tok.eos_token_id,
        )
    elapsed = time.time() - start
    
    completion_ids = out[0][inputs.input_ids.shape[1]:]
    completion = tok.decode(completion_ids, skip_special_tokens=True)
    n_new_tokens = len(completion_ids)
    
    print(f"Output tokens: {n_new_tokens}")
    print(f"Generation time: {elapsed:.2f}s ({n_new_tokens/elapsed:.1f} tokens/sec)")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    
    print("\n--- Model output ---")
    print(completion)
    print("--- End output ---\n")
    
    # Try to parse as JSON
    try:
        # Strip markdown fences if present
        clean = completion.strip()
        if clean.startswith("```"):
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
            clean = clean.strip()
        parsed = json.loads(clean)
        print("✓ Output is valid JSON")
        print(f"  Fields found: {list(parsed.keys())}")
        json_valid = True
    except (json.JSONDecodeError, IndexError) as e:
        print(f"✗ Output failed to parse as JSON: {e}")
        parsed = None
        json_valid = False
    
    # Save baseline metrics
    baseline = {
        "model": MODEL_NAME,
        "input_tokens": int(inputs.input_ids.shape[1]),
        "output_tokens": int(n_new_tokens),
        "generation_seconds": round(elapsed, 2),
        "tokens_per_second": round(n_new_tokens / elapsed, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "json_valid": json_valid,
        "parsed_output": parsed,
        "raw_output": completion,
    }
    
    with open("smoke_test/qwen_baseline.json", "w") as f:
        json.dump(baseline, f, indent=2)
    
    print(f"\n✓ Baseline saved to smoke_test/qwen_baseline.json")
    return baseline

if __name__ == "__main__":
    main()
