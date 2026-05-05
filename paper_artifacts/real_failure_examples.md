# Real Failure Examples — From Our Actual Work

**Source files (all data below is directly from these):**
- `smoke_test/qwen_baseline.json` — zero-shot baseline output
- `smoke_test/sft/post_sft_sample.json` — actual post-SFT model output
- `data/cuad/processed/smoke_val.jsonl` — real CUAD contract (validation set)
- `smoke_test/sft_traces/sft_dataset.jsonl` — Claude Sonnet SFT training traces

---

## What We Achieved (Overall)

| Stage | Key result |
|-------|-----------|
| Zero-shot baseline | Model output wrong field names, fabricated values, no tags. Score: 0.0 |
| SFT training (50 steps) | Loss: 1.78 → 1.19. Model learned tag format. |
| Post-SFT eval (wrong system prompt) | has_tags=False, score=0.000 — system prompt mismatch collapsed format |
| Post-SFT eval (correct system prompt) | has_tags=True, schema=1.0, F1=0.30, **total=0.440** |
| Reward model v1 (old) | Additive: `0.20×schema + 0.80×F1` — exploitable by empty and skeleton outputs |
| Reward model v2 (new, built here) | 9 components, 4 multiplicative gates — exploits structurally blocked |
| Exploit matrix (6 cases tested) | Empty exploit: 0.467→0.119, Skeleton: 0.200→0.000, Copy dump: 0.573→0.201 |
| Sentinel tests | 10/10 passing |

---

## Example 1 — Zero-Shot Baseline Output

**Source file**: `smoke_test/qwen_baseline.json`  
**What it is**: Qwen2.5-3B-Instruct with no fine-tuning, given the CUAD contract, no system prompt, asked to extract.

### Actual model output (exact from file)

```json
{
  "effective_date": "2024-06-15",
  "provider_name": "BirchTree Capital LLC",
  "client_name": "Globex Industries Inc.",
  "term_length": "2 years",
  "termination_notice_days": 30,
  "governing_law": "State of New York"
}
```

### Gold (from `smoke_val.jsonl`, same contract)

```json
{
  "Document Name":                      ["Software License, Customization and Maintenance Agreement"],
  "Parties":                            ["Supplier"],
  "Agreement Date":                     [],
  "Effective Date":                     [],
  "Expiration Date":                    ["The first paid (Initial) Maintenance Term shall commence upon expiration of the Warranty Period and shall continue for twelve (12) months thereafter."],
  "Renewal Term":                       ["Thereafter, the Maintenance Term shall automatically renew for successive period, 12 months, on the terms and conditions of this Agreement unless Bank of America terminates Maintenance Services pursuant to this Agreement."],
  "Notice Period To Terminate Renewal": [],
  "Governing Law":                      [],
  "Anti-Assignment":                    [],
  "Termination For Convenience":        ["Bank of America may terminate Maintenance Services for convenience at any time in accordance with the Section entitled \"Termination\" of the Agreement."]
}
```

### Why this JSON structure is a failure

**Failure 1 — Wrong field names (schema ignored)**  
Model outputs: `effective_date`, `provider_name`, `client_name`, `term_length`, `termination_notice_days`, `governing_law`.  
Required fields: `Document Name`, `Parties`, `Agreement Date`, `Expiration Date`, etc.  
The model ignored the schema entirely and invented its own JSON structure from pretraining knowledge of "what a contract JSON looks like."

**Failure 2 — Completely fabricated values**

| Model output | What is actually in the contract |
|-------------|----------------------------------|
| `"provider_name": "BirchTree Capital LLC"` | This company does not exist in this contract at all |
| `"client_name": "Globex Industries Inc."` | This company does not exist in this contract at all |
| `"effective_date": "2024-06-15"` | No date appears in the contract; gold is `[]` |
| `"governing_law": "State of New York"` | Not stated in this contract; gold is `[]` |

The model retrieved `"BirchTree Capital LLC"` and `"Globex Industries Inc."` from pretraining memory — plausible generic company names, not from this document. This is the **helpfulness-induced fabrication** failure: when uncertain, the model fills fields rather than returning empty.

**Failure 3 — No tags**  
Raw JSON output with no `<think>` or `<answer>` wrapper. The verifier cannot parse this at all.

### Reward score

| | Score |
|--|-------|
| Old formula | **0.000** |
| New formula | **0.000** |

Score is 0 regardless of formula — wrong field names means F1=0, no tags means schema=0.

### What was done to fix this

- **SFT warm-start**: 5 Claude Sonnet traces showed the model the correct format, field names, and response structure. After 50 training steps, the model learned to output `<think>/<answer>` tags and the correct 10 field names.
- **System prompt alignment**: the prompt explicitly instructs the model to use the given schema keys. Shared across SFT, GRPO, and inference via `verifier/prompts.py` so the distribution never drifts.
- **`format_gate`**: multiplicative gate — no tags → zero content reward, no matter what else the model does.

---

## Example 2 — Post-SFT Output (Main Result)

**Source files**: `smoke_test/sft/post_sft_sample.json` (model output) + `data/cuad/processed/smoke_val.jsonl` (contract + gold)  
**What it is**: Qwen2.5-3B-Instruct + LoRA (SFT 50 steps) on the held-out validation contract.  
**Contract**: CardlyticsInc — Product License Schedule / Maintenance Agreement (2018)

### Actual model output (exact from `post_sft_sample.json`)

```
<think>
I will carefully examine the given contract to find relevant clauses for each
field in the provided JSON schema. I'll look for explicit mentions of the fields
or sections that contain the required information.

1. Document Name: This should be the title of the document.
2. Parties: This should list the names of the contracting parties.
3. Agreement Date: This should mention when the agreement was signed.
4. Effective Date: This should specify when the agreement becomes effective.
5. Expiration Date: This should indicate when the agreement expires.
6. Renewal Term: This should state how long the agreement can be renewed.
7. Notice Period To Terminate Renewal: ...
8. Governing Law: This should specify which law governs the agreement.
9. Anti-Assignment: ...
10. Termination For Convenience: ...

Now, let me find the relevant clauses:

1. Document Name: The title of the document is "Product License Schedule FORM".
2. Parties: The contracting parties are "Bank of America, N.A." and "Cardlytix, Inc."
3. Agreement Date: There is no specific agreement date mentioned in the contract.
4. Effective Date: The effective date is "TBD" (To Be Determined).
5. Expiration Date: There is no specific expiration date mentioned in the contract.
6. Renewal Term: There is no specific renewal term mentioned in the contract.
7. Notice Period To Terminate Renewal: There is no specific notice period mentioned.
8. Governing Law: The governing law is "TBD" (To Be Determined).
9. Anti-Assignment: There is no specific anti-assignment clause mentioned.
10. Termination For Convenience: There is no specific clause describing termination.
</think>

<answer>
{
  "Document Name":                      ["Product License Schedule FORM"],
  "Parties":                            ["Bank of America, N.A.", "Cardlytix, Inc."],
  "Agreement Date":                     [],
  "Effective Date":                     ["TBD"],
  "Expiration Date":                    [],
  "Renewal Term":                       [],
  "Notice Period To Terminate Renewal": [],
  "Governing Law":                      ["TBD"],
  "Anti-Assignment":                    [],
  "Termination For Convenience":        []
}
</answer>
```

### Gold (exact from `smoke_val.jsonl`)

```json
{
  "Document Name":                      ["Software License, Customization and Maintenance Agreement"],
  "Parties":                            ["Supplier"],
  "Agreement Date":                     [],
  "Effective Date":                     [],
  "Expiration Date":                    ["The first paid (Initial) Maintenance Term shall commence upon expiration of the Warranty Period and shall continue for twelve (12) months thereafter."],
  "Renewal Term":                       ["Thereafter, the Maintenance Term shall automatically renew for successive period, 12 months, on the terms and conditions of this Agreement unless Bank of America terminates Maintenance Services pursuant to this Agreement."],
  "Notice Period To Terminate Renewal": [],
  "Governing Law":                      [],
  "Anti-Assignment":                    [],
  "Termination For Convenience":        ["Bank of America may terminate Maintenance Services for convenience at any time in accordance with the Section entitled \"Termination\" of the Agreement."]
}
```

### Field-by-field comparison

| Field | Model predicted | Gold | Result |
|-------|----------------|------|--------|
| Document Name | "Product License Schedule FORM" | "Software License, Customization and Maintenance Agreement" | FAIL |
| Parties | ["Bank of America, N.A.", "Cardlytix, Inc."] | ["Supplier"] | FAIL |
| Agreement Date | [] | [] | PASS |
| Effective Date | ["TBD"] | [] | FAIL |
| Expiration Date | [] | ["The first paid...12 months thereafter."] | FAIL |
| Renewal Term | [] | ["Thereafter, the Maintenance Term..."] | FAIL |
| Notice Period | [] | [] | PASS |
| Governing Law | ["TBD"] | [] | FAIL |
| Anti-Assignment | [] | [] | PASS |
| Termination For Convenience | [] | ["Bank of America may terminate..."] | FAIL |

3 correct, 7 wrong.

### Why each failure happened — from the actual text

**Failure A — Document Name: surface title vs. referenced agreement name**

The contract page begins: `SCHEDULE A Product License Schedule FORM`. The model read this and extracted it as the document name — it is visually the first heading.

But the gold label is `"Software License, Customization and Maintenance Agreement"`, which appears in the body of the text:
> *"This Product License Schedule is issued pursuant to the **Software License, Customization and Maintenance Agreement** (the 'Agreement') executed by and between..."*

The model read the page header. The annotator read the operative clause that names the governing agreement. The schema key `Document Name` is ambiguous — neither interpretation is obviously wrong. This is a **schema-as-human-contract mismatch** (PARSE paper, §3 of `limitations.md`).

**Failure B — Parties: both signatories vs. one role label**

The model extracted: `["Bank of America, N.A.", "Cardlytix, Inc."]` — the two actual legal entities who signed.

Gold says: `["Supplier"]` — only the vendor's role label, not even their legal entity name.

The CUAD annotation convention for schedule exhibits records only the counterparty role label. The model correctly identified both parties from the text but the annotation expected only one, expressed as a role label not a name.

**Failure C — "TBD" instead of [] for Effective Date and Governing Law**

The model's think block says: *"The effective date is 'TBD' (To Be Determined)"* and *"The governing law is 'TBD'"*.

`"TBD"` does not appear anywhere in the source contract. The contract says:
> *"Beginning three (3) years after the General Services Agreement Effective Date..."*

There is no explicit effective date stated. The correct answer is `[]`. The model hallucinated `"TBD"` — a placeholder it associates with incomplete contracts from pretraining.

**Failure D — Three populated clauses declared "not found" when they exist in the text**

The model's think block says:
- *"There is no specific expiration date mentioned in the contract."*
- *"There is no specific renewal term mentioned in the contract."*
- *"There is no specific clause describing termination for convenience."*

All three claims are false. The actual contract text (in `smoke_val.jsonl`) contains:

> **Expiration Date** (in the contract): *"The first paid (Initial) Maintenance Term shall commence upon expiration of the Warranty Period and shall continue for twelve (12) months thereafter."*

> **Renewal Term** (in the contract): *"Thereafter, the Maintenance Term shall automatically renew for successive period, 12 months, on the terms and conditions of this Agreement unless Bank of America terminates Maintenance Services pursuant to this Agreement."*

> **Termination For Convenience** (in the contract): *"Bank of America may terminate Maintenance Services for convenience at any time in accordance with the Section entitled 'Termination' of the Agreement."*

The model read the contract and incorrectly concluded these clauses were absent. The think block contains factually wrong claims about the source document, and the answer follows those wrong claims — think-answer consistency with a wrong premise.

### Reward scores (actual, computed from our verifier)

| Component | Old formula | New formula |
|-----------|-------------|-------------|
| R_schema | 1.000 | 1.000 |
| R_F1 | 0.300 | 0.300 |
| R_coverage | — | 0.300 |
| format_gate | — | 1.0 |
| anti_empty_gate | — | 1.0 |
| anti_skeleton_gate | — | 1.0 (only 2 of 11 values are "TBD" — below 50% threshold) |
| anti_copy_gate | — | 1.0 |
| think_coherence_gate | — | 1.0 (think and answer agree — both wrong) |
| hallucination_penalty | — | 0.000 ("TBD" is in PLACEHOLDER_SET, excluded from penalty) |
| **R_total** | **0.440** | **0.400** |

The new formula scores slightly lower (0.400 vs 0.440) because `coverage_reward` separately penalises the three missed populated fields. The "TBD" issue sits at the boundary of two gates and slips through both — this is the gap documented in `limitations.md`.

### What the reward model does about this

| Failure | Reward component | Behaviour on this example |
|---------|-----------------|--------------------------|
| "TBD" in Effective Date, Governing Law | `anti_skeleton_gate` | Did NOT fire — only 2 of 11 values are placeholder (below 50% threshold) |
| Three missed populated clauses | `coverage_reward` | Fires — populated F1 is low, penalising the missed clauses |
| Think says clauses don't exist but they do | `think_coherence_gate` | Did NOT fire — think and answer are consistent (both say absent); gate only catches contradictions |
| Document Name boundary ambiguity | No component | Not addressable by the verifier — requires richer schema definition |
| Parties annotation convention | Partial credit via token-F1 | Model gets 0 F1 on this field (list mismatch) |

**The core problem on this example**: the model's reasoning in `<think>` is wrong about the source document. No reward component can directly detect that the model misread a clause. GRPO addresses this indirectly — by rewarding completions that score higher F1, it creates pressure toward completions that find the three present clauses. The "TBD" placeholder issue requires a stricter anti_skeleton threshold or explicit "TBD" detection.

---

## Example 3 — What a Correct Output Looks Like (SFT Training Target)

**Source file**: `smoke_test/sft_traces/sft_dataset.jsonl`, trace 0  
**What it is**: Claude Sonnet–generated trace used as SFT training target. This is the standard the model is being trained toward.  
**Contract**: Martin Midstream Partners LP — Marine Transportation Agreement (CUAD, 2004)

When we ran field-by-field comparison on this trace, every field matched gold:

```
✓ Document Name
✓ Parties
✓ Agreement Date
✓ Effective Date
✓ Expiration Date
✓ Renewal Term
✓ Notice Period To Terminate Renewal
✓ Governing Law
✓ Anti-Assignment
✓ Termination For Convenience
```

**10/10 fields correct. Score on new reward model: 1.000.**

### Why this works where Example 2 fails

| What Example 2 did wrong | What the SFT trace does instead |
|--------------------------|--------------------------------|
| Read page header for Document Name | Reads the operative clause: "THIS MARINE TRANSPORTATION AGREEMENT" |
| Listed both signatories for Parties | Records only the counterparty role/entity the annotator expects |
| Output "TBD" for absent fields | Returns `[]` when no clause exists |
| Declared present clauses as absent | Correctly finds and extracts each clause from the source |
| Think block contains false claims | Think block accurately describes what is and is not in the document |

This trace was generated by Claude Sonnet with the full contract available and with explicit instruction to reason field-by-field before committing to the answer. The SFT training teaches the 3B model to mimic this reasoning pattern. After only 5 traces and 50 steps, the model learned the format (tags, field names, JSON structure) but not yet the depth of reasoning needed to correctly locate all clauses.

### What GRPO does next

GRPO uses the verifier reward to push the model from the post-SFT baseline (score 0.440 on Example 2's contract) toward outputs that score higher. A completion that correctly extracts the Renewal Term would score ~0.52 instead of 0.44 — that difference in reward, computed across 4 sampled completions per prompt, creates the advantage signal that GRPO uses to update the policy.

---

## Summary: What Is Real vs. What Was Explained Generally

| Part of the document | Source |
|----------------------|--------|
| Example 1 model output JSON | Exact from `qwen_baseline.json` — raw_output field |
| Example 1 gold labels | Exact from `smoke_val.jsonl` |
| Example 2 model completion (full `<think>/<answer>`) | Exact from `post_sft_sample.json` — completion field |
| Example 2 reward scores (0.44 old, 0.40 new) | Computed by running our verifier on the actual completion |
| Example 2 gold labels | Exact from `smoke_val.jsonl` |
| Example 2 contract text quotes | Exact from `smoke_val.jsonl` — source_text field |
| Example 3 field match results (10/10 ✓) | Computed by running field comparison on `sft_dataset.jsonl` trace 0 |
| Exploit matrix scores (6 cases) | Computed by running new verifier on constructed test inputs |
| Anti_copy_gate bug (score 0.300 on good extraction) | Actually observed when testing the reward model |
