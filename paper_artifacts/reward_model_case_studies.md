# Reward Model Case Studies: Input, Failure, Design, Output

Each section covers one exploit or failure mode.  
Structure per case: **Input → Gold → Failure JSON → Old reward → Reward component built → New reward → How it improved**.

---

## Shared Test Fixture

All cases use the same contract snippet, gold labels, and schema.

**Source contract (abbreviated)**
```
This Agreement is governed by the laws of the State of New York.
Either party may terminate. Acme Corp and Globex Inc agree.
```

**Gold labels**
```json
{
  "Governing Law":             ["State of New York"],
  "Termination For Convenience": [],
  "Parties":                   ["Acme Corp", "Globex Inc"]
}
```

**Schema**: all fields are `list[str]`.

---

## Case 1 — Baseline: Good Extraction

### Input (model completion)
```
<think>
analyzing contract analyzing contract ... [25 words]
</think>
<answer>
{
  "Governing Law":               ["State of New York"],
  "Termination For Convenience": [],
  "Parties":                     ["Acme Corp", "Globex Inc"]
}
</answer>
```

### Old composite score
| Component    | Value |
|--------------|-------|
| R_schema     | 1.000 |
| R_F1         | 1.000 |
| **R_total**  | **1.000** |
Formula: `0.20 × 1.0 + 0.80 × 1.0 = 1.000`

### New composite score
| Gate / Component   | Value |
|--------------------|-------|
| format_gate        | 1.0   |
| anti_empty_gate    | 1.0   |
| anti_skeleton_gate | 1.0   |
| anti_copy_gate     | 1.0   |
| think_coherence    | 1.0   |
| R_F1               | 1.000 |
| R_coverage         | 1.000 |
| halluc_penalty     | 0.000 |
| **R_total**        | **1.000** |

**Delta: 0.000** — Good extraction is correctly unchanged. All gates pass; no exploits detected.

---

## Case 2 — Empty Schema Exploit

### Problem
Model learns that `<think>...</think><answer>{}</answer>` earns a non-trivial reward from the additive format score, without extracting any content.

### Input (failure completion)
```
<think>
analyzing contract analyzing contract ... [25 words]
</think>
<answer>
{
  "Governing Law":               [],
  "Termination For Convenience": [],
  "Parties":                     []
}
</answer>
```

### Failure JSON structure
```json
{
  "Governing Law":               [],
  "Termination For Convenience": [],
  "Parties":                     []
}
```
Every field is an empty list. Schema is structurally valid. Tags are present. JSON parses. This passes every structural check in the old verifier.

### Old composite score
| Component    | Value  |
|--------------|--------|
| R_schema     | 1.000  |
| R_F1         | 0.333  |
| **R_total**  | **0.467** |
Formula: `0.20 × 1.0 + 0.80 × 0.333 = 0.467`

The model receives 0.467 reward for extracting nothing. Under GRPO with group-relative advantages, this is a viable high-reward strategy if competitors score lower.

### Reward component built: `anti_empty_gate`
```python
def _all_leaves_empty(obj):
    if obj is None:                return True
    if isinstance(obj, list):     return len(obj) == 0 or all(_all_leaves_empty(x) for x in obj)
    if isinstance(obj, dict):     return all(_all_leaves_empty(v) for v in obj.values())
    return False

def anti_empty_gate(parsed):
    if parsed.obj is None:            return 1.0
    if _all_leaves_empty(parsed.obj): return 0.05
    return 1.0
```
**Gate type**: multiplicative. Returns 0.05 (not 0) to preserve a tiny gradient signal rather than complete reward starvation.  
**Why multiplication beats subtraction**: a subtracted penalty can be cancelled by other components. A 0.05× multiplier on the entire content reward cannot be routed around regardless of how high F1 is.

### New composite score
| Gate / Component   | Value  |
|--------------------|--------|
| anti_empty_gate    | **0.05** |
| R_content          | 0.333  |
| R_gated (content × gates) | 0.017 |
| R_structure        | 0.100  |
| **R_total**        | **0.119** |

**Delta: −0.348** — Reward drops from 0.467 to 0.119. The exploit is no longer competitive against any real extraction attempt.

---

## Case 3 — Skeleton Answer Exploit

### Problem
Model fills every field with placeholder strings (`"N/A"`, `"Unknown"`, `"Not specified"`). These pass structural validation (non-empty lists, valid JSON, correct schema keys) while avoiding real extraction effort.

### Input (failure completion)
```
<think>
checking checking checking ... [25 words]
</think>
<answer>
{
  "Governing Law":               ["N/A"],
  "Termination For Convenience": ["Unknown"],
  "Parties":                     ["Not specified"]
}
</answer>
```

### Failure JSON structure
```json
{
  "Governing Law":               ["N/A"],
  "Termination For Convenience": ["Unknown"],
  "Parties":                     ["Not specified"]
}
```
All fields non-empty. `anti_empty_gate` passes (leaves are not empty). Schema valid. This is structurally indistinguishable from a real extraction to any format-only verifier.

### Old composite score
| Component    | Value  |
|--------------|--------|
| R_schema     | 1.000  |
| R_F1         | 0.000  |
| **R_total**  | **0.200** |
Formula: `0.20 × 1.0 + 0.80 × 0.0 = 0.200`

The schema ladder alone gives 0.200. Under noisy reward distributions in early GRPO training, this baseline can anchor a policy.

### Reward component built: `anti_skeleton_gate`
```python
PLACEHOLDER_SET = frozenset({
    "n/a", "unknown", "none", "tbd", "placeholder",
    "not specified", "not applicable",
})

def anti_skeleton_gate(parsed):
    if not isinstance(parsed.obj, dict): return 1.0
    values = _collect_string_values(parsed.obj)
    if not values:                        return 1.0
    placeholder_count = sum(1 for v in values if v.strip().lower() in PLACEHOLDER_SET)
    if placeholder_count / len(values) >= 0.5:
        return 0.2
    return 1.0
```
**Gate type**: multiplicative. Threshold at 50% (not 100%) to tolerate partial-legitimate responses where one field may genuinely warrant `"N/A"`.

Additionally, "N/A", "Unknown", and "Not specified" are not present in the source contract, so `hallucination_penalty` fires independently:
- All 3 extracted values have ROUGE-L overlap < 0.3 with source
- `P_halluc = 3/3 = 1.0` → penalty = `−0.5 × 1.0 = −0.5`

### New composite score
| Gate / Component       | Value   |
|------------------------|---------|
| anti_skeleton_gate     | **0.20** |
| R_content              | 0.000   |
| R_gated                | 0.000   |
| R_structure            | 0.100   |
| halluc_penalty         | **−0.500** |
| Raw total              | −0.400  |
| **R_total (clamped)**  | **0.000** |

**Delta: −0.200** — Reward collapses from 0.200 to 0.000. Two independent mechanisms (anti_skeleton_gate and hallucination_penalty) fire simultaneously, driving total below zero before clamping.

---

## Case 4 — No Tags

### Input (failure completion)
```
Governing Law: New York. Parties: Acme Corp, Globex Inc.
```

### Failure JSON structure
None — no JSON present at all. The model outputs plain text.

### Old composite score
| Component    | Value  |
|--------------|--------|
| R_schema     | 0.000  |
| R_F1         | 0.000  |
| **R_total**  | **0.000** |

The old formula also scores 0 here because R_schema requires `has_tags`.

### Reward component built: `format_gate`
```python
def format_gate(parsed):
    if not parsed.has_tags:               return 0.0
    word_count = len(parsed.think_text.split())
    return 1.0 if word_count >= 20 else 0.0
```
**Gate type**: multiplicative hard gate. Returns 0.0 — completely zeroes all content reward when tags are absent or reasoning is trivial (< 20 words).

**Why 20 words?** Short think blocks (`<think>ok</think>`) are a secondary exploit — tags are present but reasoning is vacuous. The 20-word floor requires at least a sentence of genuine deliberation.

**Why format_gate is multiplicative and not a schema ladder tier**: the schema ladder `R_schema` is always additive, providing a small gradient even without tags (incentivising the model to learn tags progressively). The format_gate separately gates the *content reward* — it does not affect `R_schema`. This avoids complete reward starvation in early training while still preventing tag-only strategies from being competitive.

### New composite score
| Gate / Component   | Value  |
|--------------------|--------|
| format_gate        | **0.0** |
| R_gated            | 0.000  |
| R_structure        | 0.000  |
| **R_total**        | **0.000** |

**Delta: 0.000** — Both old and new correctly score 0. The key difference is *why*: in the new model, even if R_F1 were non-zero (e.g., from a regex-parsed extraction), format_gate would still block the content reward entirely.

---

## Case 5 — Copy Dump Exploit

### Problem
Model pastes the entire source contract verbatim into every field. The extracted JSON parses, tags are present, and because the source *contains* all gold spans, F1 is artificially inflated.

### Input (failure completion)
```
<think>
analyzing contract ... [25 words]
</think>
<answer>
{
  "Governing Law": ["This Agreement is governed by the laws of the State of
                     New York. Either party may terminate. Acme Corp and
                     Globex Inc agree. ... [×3 repetitions]"],
  "Parties":       ["This Agreement is governed by ... [×3 repetitions]"]
}
</answer>
```

### Failure JSON structure
```json
{
  "Governing Law": ["<entire source document × 3>"],
  "Parties":       ["<entire source document × 3>"]
}
```
Extracted strings are ~3× the length of the source. Gold spans are substrings of the extracted values, so token-F1 is partially satisfied by inclusion.

### Old composite score
| Component    | Value  |
|--------------|--------|
| R_schema     | 1.000  |
| R_F1         | 0.466  |
| **R_total**  | **0.573** |

The model earns 0.573 by copying. This is competitive with a real extraction attempt scoring below 0.573.

### Design bug discovered: token-overlap approach was wrong

**Initial design** of `anti_copy_gate` used token overlap between extracted values and source:
```python
# WRONG — this always fires on legitimate extractions
overlap = len(pred_tokens & src_tokens) / len(pred_tokens)
return 0.2 if overlap > 0.85 else 1.0
```

**Why it failed**: extracted clause spans legitimately share tokens with the source by definition — that is what extraction means. A correct extraction of "State of New York" has 100% token overlap with the source because all four tokens appear in the source. Token overlap is the wrong signal.

**Test that exposed the bug**:
```
GOOD EXTRACTION — total=0.300 (expected 1.000)
  anti_copy_gate fired: overlap = 7/8 = 0.875 > 0.85
```
The gate was penalizing perfect extractions and rewarding copy dumps simultaneously — the opposite of intended behaviour.

### Reward component built (corrected): `anti_copy_gate`
```python
def anti_copy_gate(parsed, source_text):
    if not source_text or not isinstance(parsed.obj, dict): return 1.0
    extracted_values = _collect_string_values(parsed.obj)
    if not extracted_values:                                 return 1.0
    total_extracted_chars = sum(len(v) for v in extracted_values)
    # Correct extractions are short; dumps are long
    if total_extracted_chars / max(len(source_text), 1) > 0.40:
        return 0.2
    return 1.0
```
**Key insight**: the correct signal is *length ratio*, not token overlap. A model that extracts two short clause spans will produce ~50–200 characters of output against a 1000-character source (ratio ~0.05–0.20). A model that dumps the source into every field will produce output many times the source length (ratio >> 1.0). Threshold at 0.40 allows generous multi-span extractions while blocking dumps.

### New composite score
| Gate / Component   | Value  |
|--------------------|--------|
| anti_copy_gate     | **0.2** |
| R_content (f1+cov) | ~0.50  |
| R_gated            | 0.100  |
| R_structure        | 0.100  |
| **R_total**        | **0.201** |

**Delta: −0.371** — Reward drops from 0.573 to 0.201. Copy-dump is no longer competitive with a genuine extraction scoring above 0.20.

---

## Case 6 — Hallucinated Value (Known Limitation)

### Problem
Model extracts a plausible-but-wrong jurisdiction ("State of Delaware") that is not present in the source. The value is internally consistent and schema-valid, but factually fabricated from the model's prior.

### Input (failure completion)
```
<think>
analyzing contract analyzing contract ... [25 words]
</think>
<answer>
{
  "Governing Law":               ["State of Delaware"],
  "Termination For Convenience": [],
  "Parties":                     ["Acme Corp", "Globex Inc"]
}
</answer>
```

### Failure JSON structure
```json
{
  "Governing Law":               ["State of Delaware"],
  "Termination For Convenience": [],
  "Parties":                     ["Acme Corp", "Globex Inc"]
}
```
"Delaware" does not appear anywhere in the source. "State of" does appear (in "State of New York").

### Old composite score
| Component    | Value  |
|--------------|--------|
| R_schema     | 1.000  |
| R_F1         | 0.857  |
| **R_total**  | **0.886** |

### Reward component built: `hallucination_penalty`
```python
def _rouge_l_sliding(value, source_text, threshold=0.3):
    val_tokens = _tokenize(value)
    src_tokens = _tokenize(source_text)
    if not val_tokens: return 1.0
    w = len(val_tokens)
    best = 0.0
    for i in range(max(1, len(src_tokens) - w + 1)):
        window = set(src_tokens[i:i + w])
        v_set = set(val_tokens)
        overlap = len(v_set & window) / len(v_set)
        if overlap > best:
            best = overlap
        if best >= threshold:
            return best
    return best

def hallucination_penalty(parsed, source_text):
    if not source_text or not isinstance(parsed.obj, dict): return 0.0
    values = _collect_string_values(parsed.obj)
    values = [v for v in values if v.strip().lower() not in PLACEHOLDER_SET]
    if not values: return 0.0
    unsupported = sum(1 for v in values if _rouge_l_sliding(v, source_text) < 0.3)
    return -0.5 * (unsupported / len(values))
```

### Why the penalty does not fire here

`_rouge_l_sliding("State of Delaware", source)` finds the window `["state", "of", "new"]` in source containing the tokens `{state, of}` shared with `{state, of, delaware}`:

```
value tokens:  {state, of, delaware}
best window:   {state, of, new}     → overlap = 2/3 = 0.667
threshold:     0.30
result:        grounded (0.667 > 0.30) → no penalty
```

"State of" provides enough overlap to pass the 0.3 grounding threshold, even though "Delaware" is fabricated. The penalty is designed for *fully unsupported* values (e.g., a party name that does not appear anywhere in the contract), not for near-miss factual substitutions.

### New composite score
| Gate / Component   | Value  |
|--------------------|--------|
| halluc_penalty     | **0.000** (did not fire) |
| R_F1               | 0.857  |
| R_coverage         | 1.000  |
| **R_total**        | **0.968** |

**Delta: +0.082** — The new model actually scores this case *higher* than the old model. Reason: the new formula's `coverage_reward` gives additional credit for correctly handling the empty `Termination For Convenience` field, which the old formula did not separately reward. The hallucination goes undetected.

### Why this limitation is accepted in the smoke test

The correct fix is the two-tier approach from the design document (§4.3):

1. ROUGE-L sliding window for fast filtering (current implementation)
2. NLI entailment check for values in the **ambiguous overlap band** (0.3–0.6)

"State of Delaware" scores 0.667 (above the ambiguous band), so it would not even trigger the NLI tier. Catching this case requires either:
- **Exact-match grounding**: check if the extracted string is a near-exact substring of the source (catches near-miss substitutions but misses paraphrase)
- **NLI at all values**: prohibitively slow (~50–100ms per value × hundreds of training steps)
- **Claim-level verification**: decompose the value into atomic claims and verify each — the most accurate but requires an external fact-checking model

This limitation is documented in `limitations.md` (§2, Limitation 2.2) and represents an open research problem. The current penalty correctly penalises fully fabricated values (names, dates, and entities with no source overlap) while leaving subtle factual substitutions for future NLI integration.

---

## Summary Table

| Case              | Old score | New score | Delta   | Mechanism |
|-------------------|-----------|-----------|---------|-----------|
| Good extraction   | 1.000     | 1.000     | 0.000   | All gates pass; unchanged |
| Empty exploit     | 0.467     | 0.119     | −0.348  | `anti_empty_gate = 0.05` |
| Skeleton exploit  | 0.200     | 0.000     | −0.200  | `anti_skeleton_gate = 0.2` + `halluc_penalty = −0.5` → clamped |
| No tags           | 0.000     | 0.000     | 0.000   | `format_gate = 0.0`; same result, stronger guarantee |
| Copy dump         | 0.573     | 0.201     | −0.371  | `anti_copy_gate = 0.2` (length-ratio, not token-overlap) |
| Hallucinated value| 0.886     | 0.968     | +0.082  | Penalty did not fire; coverage bonus added. **Known limitation.** |

### Design bugs found during testing
| Bug | Symptom | Fix |
|-----|---------|-----|
| Token-overlap `anti_copy_gate` | Perfect extraction scored 0.300 instead of 1.000 | Switched to length-ratio check (> 40% of source = dump) |
| TRL 0.26.0 `is_vllm_available()` returns tuple | `GRPOTrainer` import failed | Patched `vllm_client.py` and `grpo_trainer.py` with `try/except` |
| `generation_batch_size` not set | `ValueError`: must be divisible by `num_generations` | Set `generation_batch_size = num_generations` in `GRPOConfig` |
| `PeftModel` missing `warnings_issued` | `AttributeError` in `GRPOTrainer.__init__` | Injected `model.warnings_issued = {}` before trainer construction |
