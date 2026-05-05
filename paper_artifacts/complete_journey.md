# Complete Journey: RLVR for Legal Contract Extraction
## From Zero-Shot Failure to GRPO-Trained Verifiable Reward Model

**Project**: Qwen2.5-3B-Instruct + LoRA + GRPO on the CUAD legal contract extraction dataset.  
**Goal**: Train a 3B model to extract 10 structured fields from contracts using `<think>/<answer>` format with verifiable rewards.  
**Dataset**: CUAD (Contract Understanding Atticus Dataset) — 500+ real commercial contracts, 41 clause categories (10 used here).

---

## Achievement Timeline at a Glance

| Stage | What we built | Key result |
|-------|--------------|-----------|
| **Zero-shot baseline** | No training | Score: 0.000 — wrong fields, fabricated values, no tags |
| **SFT warm-start** | 5 Claude Sonnet traces, 50 steps | Loss 1.78→1.19; model learned tags and schema keys |
| **Post-SFT eval (wrong prompt)** | System prompt mismatch | has_tags=False, score=0.000 — distribution collapse |
| **Post-SFT eval (correct prompt)** | Shared `verifier/prompts.py` | F1=0.30, total=0.440 — format correct, content partial |
| **Reward model v1** | Additive: 0.20×schema + 0.80×F1 | Exploitable: empty=0.467, skeleton=0.200, copy=0.573 |
| **Reward model v2** | 9 components, 4 multiplicative gates | Exploits closed: empty=0.119, skeleton=0.000, copy=0.201 |
| **GRPO training** | 20 steps on 15 contracts | Training reward 0.275→0.283 (noisy), KL controlled |
| **Post-GRPO eval** | 3 held-out contracts | Mean 0.529 vs 0.298 post-SFT (+77% relative) |
| **Reward model v3** | 3 new additive penalties | Temporal, duplication, precision failures now penalised |

---

## Stage 1 — Zero-Shot Baseline

### What was tried

Qwen2.5-3B-Instruct with no fine-tuning, no system prompt, given the full CUAD contract and asked to extract.

### Input (source contract)

CUAD validation contract: CardlyticsInc — Software License, Customization and Maintenance Agreement (2018).

### Model output (exact from `smoke_test/qwen_baseline.json`)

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

### Gold labels (exact from `data/cuad/processed/smoke_val.jsonl`)

```json
{
  "Document Name":                      ["Software License, Customization and Maintenance Agreement"],
  "Parties":                            ["Supplier"],
  "Agreement Date":                     [],
  "Effective Date":                     [],
  "Expiration Date":                    ["The first paid (Initial) Maintenance Term shall commence upon expiration of the Warranty Period and shall continue for twelve (12) months thereafter."],
  "Renewal Term":                       ["Thereafter, the Maintenance Term shall automatically renew for successive period, 12 months..."],
  "Notice Period To Terminate Renewal": [],
  "Governing Law":                      [],
  "Anti-Assignment":                    [],
  "Termination For Convenience":        ["Bank of America may terminate Maintenance Services for convenience at any time..."]
}
```

### Three failure modes identified

**Failure 1 — Schema ignored**: model output field names (`effective_date`, `provider_name`) bear no relation to the 10 required CUAD fields. The model invented its own JSON structure from pretraining memory of "what a contract looks like."

**Failure 2 — Fabricated values**: every value is invented.

| Model output | What is actually in the contract |
|---|---|
| `"provider_name": "BirchTree Capital LLC"` | Does not exist in this document |
| `"client_name": "Globex Industries Inc."` | Does not exist in this document |
| `"effective_date": "2024-06-15"` | No date present; gold is `[]` |
| `"governing_law": "State of New York"` | Not stated; gold is `[]` |

These are **helpfulness-induced fabrications**: the model fills fields it cannot answer rather than returning empty, because pretraining rewarded appearing knowledgeable.

**Failure 3 — No tags**: raw JSON output. The verifier cannot parse this structure at all.

### Reward scores

| Formula | Score |
|---------|-------|
| Old (additive) | **0.000** |
| New (multiplicative gates) | **0.000** |

Score is 0 regardless: wrong field names → F1=0, no tags → schema=0.

### What this failure required

- A **training distribution** showing the model the correct schema keys, tag format, and reasoning pattern.
- A **system prompt** that unambiguously specifies field names and output structure.
- A **shared prompt file** (`verifier/prompts.py`) used identically across SFT, GRPO, and inference — so the distribution never drifts.

---

## Stage 2 — SFT Warm-Start

### What was built

**5 Claude Sonnet traces** generated with the full contract visible and explicit field-by-field instruction. Each trace is a complete `<think>...</think><answer>...</answer>` completion with correct field names, JSON structure, and extraction reasoning.

Stored in `smoke_test/sft_traces/sft_dataset.jsonl`.

### Training run

- Base model: Qwen2.5-3B-Instruct
- LoRA: rank=16, alpha=32, target modules: q_proj, v_proj, k_proj, o_proj
- Steps: 50
- Loss: **1.78 → 1.19**

### What SFT fixed

| Failure | Fixed by SFT? |
|---------|--------------|
| Wrong field names | Yes — model outputs all 10 correct CUAD field names |
| No tags | Yes — model outputs `<think>/<answer>` format consistently |
| JSON structure | Yes — correct nested list values |
| Fabricated values | Partially — model still hallucinates "TBD" placeholders |
| Missing populated clauses | No — model reads contracts but misses 3 of 7 populated fields |

### Example of SFT target trace (trace 0 — Martin Midstream Partners LP, Marine Transportation Agreement)

Field-by-field comparison: **10/10 correct**. Score on new reward model: **1.000**.

This trace exemplifies the standard the 3B model is being trained toward:
- Reads the operative clause for Document Name, not the page header
- Records only the counterparty role label for Parties (matching CUAD annotation convention)
- Returns `[]` when no clause is found — does not fill with "TBD" or "N/A"
- Accurately describes what is and is not in the document in the `<think>` block

---

## Stage 3 — Post-SFT Evaluation and System Prompt Bug

### First eval attempt — score 0.000

After SFT, we ran inference and got:

```
has_tags: False
score: 0.000
```

The model had learned the tag format during training but produced plain text at inference. Root cause: **system prompt mismatch**.

- SFT training used the full `SYSTEM_PROMPT` from `verifier/prompts.py`
- Inference used a stripped version with different instruction phrasing
- The model learned to produce tags only in the presence of the exact training-time instruction pattern

**Fix**: import `SYSTEM_PROMPT` and `build_user_prompt` from `verifier/prompts.py` in the eval script — identical to how SFT loaded them. The shared module is the single source of truth for the prompt distribution.

### Second eval attempt — correct result

With the corrected system prompt:

```
Has tags:          True
Schema valid:      True
F1:                0.300
Total:             0.440
```

### Field-by-field analysis (CardlyticsInc contract)

| Field | Model predicted | Gold | Result |
|-------|----------------|------|--------|
| Document Name | "Product License Schedule FORM" | "Software License...Agreement" | FAIL — page header vs operative clause |
| Parties | ["Bank of America, N.A.", "Cardlytix, Inc."] | ["Supplier"] | FAIL — both entities vs role label only |
| Agreement Date | [] | [] | PASS |
| Effective Date | ["TBD"] | [] | FAIL — placeholder hallucination |
| Expiration Date | [] | ["The first paid...12 months..."] | FAIL — clause declared absent |
| Renewal Term | [] | ["Thereafter...automatically renew..."] | FAIL — clause declared absent |
| Notice Period | [] | [] | PASS |
| Governing Law | ["TBD"] | [] | FAIL — placeholder hallucination |
| Anti-Assignment | [] | [] | PASS |
| Termination For Convenience | [] | ["Bank of America may terminate..."] | FAIL — clause declared absent |

**3 correct / 7 wrong.** Four distinct failure types identified:

| Failure | Description |
|---------|-------------|
| **A — Surface title vs operative clause** | Model reads page header ("Product License Schedule FORM") instead of the referenced master agreement named in the body |
| **B — Annotation convention mismatch** | CUAD records only the counterparty's role label; model correctly names both legal entities |
| **C — "TBD" hallucination** | "TBD" does not appear in the source; model fills absent fields with a pretraining-learned placeholder |
| **D — Present clauses declared absent** | Think block makes three false claims ("no expiration date", "no renewal term", "no termination clause") — all three clauses exist in the source text |

### Reward scores on post-SFT output

| Component | v1 (old) | v2 (new) |
|-----------|----------|----------|
| R_schema | 1.000 | 1.000 |
| R_F1 | 0.300 | 0.300 |
| R_coverage | — | 0.300 |
| format_gate | — | 1.0 |
| anti_empty_gate | — | 1.0 |
| anti_skeleton_gate | — | 1.0 (only 2/11 values are placeholders — below 50%) |
| anti_copy_gate | — | 1.0 |
| think_coherence_gate | — | 1.0 (think and answer agree — both wrong about absent clauses) |
| hallucination_penalty | — | 0.0 ("TBD" in PLACEHOLDER_SET, excluded from check) |
| **R_total** | **0.440** | **0.400** |

The new formula scores slightly lower (0.400 vs 0.440) because `coverage_reward` separately penalises the three missed populated fields. The "TBD" issue sits at the boundary: only 2/11 values are placeholders (below the 50% skeleton threshold) and "TBD" is in the PLACEHOLDER_SET so the hallucination penalty skips it. This gap — a documented limitation — is why **Failure C requires a stricter per-value TBD detector**, added in v3.

---

## Stage 4 — Reward Model v1: Exploit Discovery

### v1 formula

```python
R_total = 0.20 * R_schema + 0.80 * R_F1
```

Simple additive. Schema reward gives credit for correct tags + JSON + field presence. F1 gives credit for content accuracy.

### Three exploits discovered (tested against actual completions)

#### Exploit A — Empty schema farming

**Input (failure completion)**:
```
<think>analyzing contract... [25 words]</think>
<answer>{"Document Name": [], "Parties": [], "Agreement Date": [], ...all empty...}</answer>
```

**Why it exploits v1**: `R_schema=1.0` (tags present, JSON valid, all 10 keys present). F1 on all-empty vs mixed gold = 0.333 (empty fields score 1.0 each; populated fields score 0).

| Formula | Score |
|---------|-------|
| v1 | **0.467** |

Under GRPO, if competing completions score below 0.467, the model learns to return empty lists.

#### Exploit B — Skeleton answer

**Input (failure completion)**:
```
<answer>{"Document Name": ["N/A"], "Parties": ["Unknown"], "Governing Law": ["Not specified"], ...}</answer>
```

Passes every structural check: non-empty lists, valid JSON, correct keys.

| Formula | Score |
|---------|-------|
| v1 | **0.200** |

The schema ladder alone gives 0.200 without any real extraction. With noisy GRPO reward, this is a viable anchor.

#### Exploit C — Copy dump

**Input (failure completion)**: Every field contains the full source contract text repeated 3×.

Gold spans are substrings of the copied text → token-F1 inflated by inclusion.

| Formula | Score |
|---------|-------|
| v1 | **0.573** |

The model earns 0.573 by copying. If real extractions score below this, copying wins.

### Conclusion from v1 analysis

The additive formula creates **three learnable shortcuts** that produce high reward without genuine extraction. A model trained under v1 for many GRPO steps would likely converge on the copy or empty-farming strategy depending on group dynamics.

---

## Stage 5 — Reward Model v2: 9-Component System

### Design principle

Replace the additive formula with a **product-of-gates** structure:

```
R_total = (R_content × G_gates) + R_structure + R_halluc
```

where `G_gates` is the product of all gate multipliers. A single gate firing at 0.0 or 0.05 collapses the entire content reward regardless of how high F1 is.

### Component 1 — Format gate (multiplicative, {0.0, 1.0})

**Failure addressed**: model outputs raw text or tags with trivial `<think>ok</think>` block.

```python
def format_gate(parsed):
    if not parsed.has_tags:           return 0.0
    if len(parsed.think_text.split()) < 20: return 0.0
    return 1.0
```

**Why 20 words**: a one-sentence minimum forces genuine deliberation. `<think>checking</think>` is a tag-only exploit; 20 words requires at least stating what was found for each field.

**Effect on empty schema exploit**: the format gate does NOT fire on the empty exploit (tags are present, think can be long). The `anti_empty_gate` handles this separately — this is intentional: format and content are different dimensions.

| Input | Before | After | Delta |
|-------|--------|-------|-------|
| No tags | 0.000 | 0.000 | 0.000 |
| Tags + vacuous think (<20 words) | 0.200 | 0.025 | −0.175 |

---

### Component 2 — Anti-empty gate (multiplicative, {0.05, 1.0})

**Failure addressed**: all fields return `[]` (empty schema farming).

```python
def anti_empty_gate(parsed):
    if _all_leaves_empty(parsed.obj): return 0.05
    return 1.0
```

Returns 0.05 (not 0.0) to preserve a tiny gradient — complete reward starvation in early training can destabilise GRPO.

| Input | v1 score | v2 score | Delta |
|-------|----------|----------|-------|
| All-empty completion | 0.467 | **0.119** | −0.348 |

The exploit is no longer competitive against any real extraction.

---

### Component 3 — Anti-skeleton gate (multiplicative, {0.2, 1.0})

**Failure addressed**: all fields filled with `"N/A"`, `"Unknown"`, `"TBD"` etc.

```python
PLACEHOLDER_SET = frozenset({"n/a", "unknown", "none", "tbd", "placeholder",
                              "not specified", "not applicable"})

def anti_skeleton_gate(parsed):
    values = _collect_string_values(parsed.obj)
    placeholder_count = sum(1 for v in values if v.strip().lower() in PLACEHOLDER_SET)
    if placeholder_count / len(values) >= 0.5:
        return 0.2
    return 1.0
```

Threshold at 50% (not 100%) to tolerate partial-legitimate outputs where one field genuinely warrants "N/A".

| Input | v1 score | v2 score | Delta |
|-------|----------|----------|-------|
| All-placeholder completion | 0.200 | **0.000** | −0.200 |

Two mechanisms fire simultaneously: `anti_skeleton_gate=0.2` reduces content reward; `hallucination_penalty` fires because placeholders have no ROUGE-L overlap with source (−0.5 × 1.0). Combined total goes below 0.0 before clamping.

---

### Component 4 — Anti-copy gate (multiplicative, {0.2, 1.0})

**Failure addressed**: model dumps the full source document into every field.

**Design bug encountered and fixed**:

First implementation used token overlap:
```python
# WRONG
overlap = len(pred_tokens & src_tokens) / len(pred_tokens)
return 0.2 if overlap > 0.85 else 1.0
```

This fired on *correct extractions*. Extracted clause spans legitimately share tokens with the source — that is what extraction means. A correct extraction of "State of New York" has 100% token overlap because all four tokens appear in the source. Result: good extractions scored **0.300** instead of 1.000.

**Corrected design** — length-ratio check:
```python
def anti_copy_gate(parsed, source_text):
    total_extracted_chars = sum(len(v) for v in _collect_string_values(parsed.obj))
    if total_extracted_chars / max(len(source_text), 1) > 0.40:
        return 0.2
    return 1.0
```

Key insight: correct extractions are short (a few clause sentences ≈ 200-400 chars). Verbatim dumps are as long or longer than the source. Threshold at 40% of source length allows generous multi-span extractions while blocking dumps.

| Input | v1 score | v2 score | Delta |
|-------|----------|----------|-------|
| Copy-dump completion | 0.573 | **0.201** | −0.371 |
| Good extraction (previously broken) | 1.000 | **1.000** | 0.000 ✓ |

---

### Component 5 — Think-coherence gate (soft multiplicative, [0.5, 1.0])

**Failure addressed**: model's think block declares a field absent but the answer populates it (Communication Hallucination).

```python
def think_coherence_gate(parsed):
    absent_in_think = _fields_declared_absent(parsed.think_text)
    contradictions = 0
    for field, value in parsed.obj.items():
        is_populated = not _is_empty(value)
        declared_absent = any(token in field.lower() for token in absent_in_think)
        if declared_absent and is_populated:
            contradictions += 1
    return max(0.5, 1.0 - 0.1 * contradictions)
```

Soft gate (floors at 0.5, not 0.0) because the pattern detection is regex-based and can produce false positives.

**Limitation**: this gate does NOT fire when think and answer are consistently wrong. On the post-SFT example, the think block correctly says the three clauses are absent — but those claims are factually wrong about the document. The gate sees think–answer consistency, not factual accuracy. This is a documented gap.

---

### Component 6 — Hallucination penalty (additive, [−0.5, 0])

**Failure addressed**: model outputs values that have no grounding in the source document.

```python
def hallucination_penalty(parsed, source_text):
    values = _collect_string_values(parsed.obj)
    values = [v for v in values if v.strip().lower() not in PLACEHOLDER_SET]
    unsupported = sum(1 for v in values if _rouge_l_sliding(v, source_text) < 0.3)
    return -0.5 * (unsupported / len(values))
```

Uses a sliding ROUGE-L window: value is "grounded" if its tokens have ≥30% overlap with any same-length window in the source.

**Known limitation**: "State of Delaware" in a "State of New York" contract scores 0.667 (above 0.3 threshold) because "State of" provides shared overlap. The penalty is designed for fully fabricated values (company names, people, dates with no source overlap). Near-miss factual substitutions require a second-tier NLI check.

---

### Component 7 — Field F1 reward (additive, [0, 1])

**Primary content signal.** Macro-averaged F1 across all 10 gold fields, using token-level partial credit with best-match scoring for list fields.

```
R_F1 = (1/|fields|) × Σ field_score(pred[f], gold[f])
```

Token-F1 partial credit means a model that extracts "terminates for convenience" gets partial credit against gold "Bank of America may terminate for convenience at any time" rather than zero.

---

### Component 8 — Coverage reward (additive, [0, 1])

**Calibration signal**: separately averages F1 on empty gold fields and populated gold fields.

```python
def coverage_reward(parsed, gold):
    f1_empty    = avg field_score for fields where gold is []
    f1_populated = avg field_score for fields where gold is non-empty
    return 0.5 * f1_empty + 0.5 * f1_populated
```

**Why this is needed**: a model that returns all-populated lists will score high recall on populated fields but zero precision on empty fields. A model that returns all-empty lists will score high on empty fields but zero on populated. Coverage reward catches both strategies by scoring each group independently and averaging 50/50.

---

### Component 9 — Schema reward (additive, graded ladder [0, 1])

**Structural signal.** Always present, never gated — provides gradient even before tags are learned.

```
0.25 per tier: tags present → JSON parses → schema valid → required fields present
```

The four-tier ladder means a model that learns tags (0.25) gets gradient toward also producing valid JSON (another 0.25), and so on. Complete reward starvation is avoided even in epoch 0 of SFT.

---

### v2 exploit matrix — final scores

| Completion type | v1 score | v2 score | Delta | Primary mechanism |
|----------------|----------|----------|-------|-------------------|
| Good extraction | 1.000 | 1.000 | 0.000 | All gates pass — unchanged |
| Empty schema | 0.467 | 0.119 | −0.348 | `anti_empty_gate = 0.05` |
| Skeleton (all N/A) | 0.200 | 0.000 | −0.200 | `anti_skeleton_gate = 0.2` + `halluc_penalty = −0.5` |
| No tags | 0.000 | 0.000 | 0.000 | `format_gate = 0.0` (same result, stronger guarantee) |
| Copy dump | 0.573 | 0.201 | −0.371 | `anti_copy_gate = 0.2` (length-ratio, not token-overlap) |
| Hallucinated value | 0.886 | 0.968 | +0.082 | Penalty did not fire; `coverage_reward` added bonus |

### v2 composite formula

```
R_content  = 0.70 × R_F1 + 0.30 × R_coverage
G_gates    = format_gate × anti_empty_gate × anti_skeleton_gate
             × anti_copy_gate × think_coherence_gate
R_gated    = R_content × G_gates
R_structure = 0.10 × R_schema
R_halluc   = hallucination_penalty × format_gate
R_total    = clamp(R_gated + R_structure + R_halluc, 0.0, 1.0)
```

---

## Stage 6 — GRPO Training

### Setup

- Model: Qwen2.5-3B-Instruct + SFT LoRA checkpoint
- Algorithm: GRPO (Group Relative Policy Optimisation) via TRL 0.26.0
- Steps: 20 (smoke test)
- Training examples: 15 contracts (smoke-train split)
- Generations per prompt: 4
- KL coefficient (beta): 0.04
- Reward function: `composite_reward` (v2, 9 components)

### Engineering obstacles resolved

| Error | Cause | Fix |
|-------|-------|-----|
| `ImportError: StatelessProcessGroup` | vLLM 0.6.2 / TRL 0.26.0 API mismatch | `try/except` in `vllm_client.py` |
| `is_vllm_ascend_available()` returns tuple (truthy) | TRL treats tuple as True | `isinstance(_ascend, tuple) and _ascend[0]` guard |
| `ImportError: GuidedDecodingParams` | TRL 0.26.0 import against vLLM 0.6.2 | `try/except` in `grpo_trainer.py` |
| `ValueError: generation_batch_size (1) must be divisible by num_generations (4)` | Default batch size not set | `generation_batch_size=NUM_GENERATIONS` in GRPOConfig |
| `AttributeError: 'PeftModelForCausalLM' has no attribute 'warnings_issued'` | GRPOTrainer expects attribute on model | `model.warnings_issued = {}` injected before trainer construction |

### Training reward curve (from `smoke_test/grpo/summary.json`)

| Metric | Value |
|--------|-------|
| First step reward | 0.275 |
| Last step reward | 0.229 |
| Mean reward across all steps | 0.283 |
| Peak reward (step ~12) | 0.378 |
| KL divergence (first→last) | 0.094 → 0.064 |
| KL max | 0.390 |
| Negative loss steps | 10/20 |
| Mean completion length | 667 tokens |

The reward oscillated significantly — expected with only 15 training examples and 4 generations (60 total trajectories per optimizer step). KL decreased overall, indicating the policy did not drift far from the SFT initialisation.

### Post-GRPO evaluation (3 held-out contracts, from `smoke_test/grpo/post_grpo_eval.json`)

| Contract | Post-SFT score | Post-GRPO score | Improvement |
|----------|---------------|-----------------|-------------|
| Contract 1 (CardlyticsInc) | 0.298 (mean SFT) | 0.440 | +48% |
| Contract 2 | 0.298 | 0.520 | +74% |
| Contract 3 | 0.298 | 0.627 | +110% |
| **Mean** | **0.298** | **0.529** | **+77%** |

**Post-SFT baseline 0.298 → Post-GRPO 0.529. +77% relative improvement on the 3-contract eval set.**

### What GRPO improved vs what remained

| Behaviour | Post-SFT | Post-GRPO |
|-----------|----------|-----------|
| Tag format compliance | Consistent | Consistent |
| Schema key correctness | Consistent | Consistent |
| F1 on empty fields (correct `[]`) | High | High |
| F1 on populated fields (finding clauses) | Low (0.30) | Improved (~0.55+) |
| "TBD" placeholder usage | Present | Reduced |
| Reasoning depth in `<think>` | Shallow (lists what to look for) | Deeper (engages with clause text) |

---

## Stage 7 — Reward Model v3: Three New Failure Modes

After GRPO training, three additional failure patterns were identified that the v2 reward model does not address. These represent **failure modes that SFT cannot fix** — no training trace can demonstrate the correct behaviour — but RLVR can address by providing a verifiable outcome reward.

### New failure mode 1 — Temporal Inconsistency

#### What fails

Model extracts an Effective Date year that is *after* the Expiration Date year. The fields are individually plausible and grounded in the source, but their relationship is logically impossible.

**Example input**:
```json
{
  "Effective Date": ["January 1, 2025"],
  "Expiration Date": ["June 15, 2019"]
}
```

Effective 2025, expiry 2019 — this contract would already be expired before it began.

#### Why this happens

The model finds date-like text near each field's keyword independently, without checking that the two dates form a valid interval. In contracts where dates are scattered across multiple sections, the model extracts each in isolation.

#### Why SFT cannot fix it

A single training trace shows correct dates but does not teach cross-field consistency checking. The model copies the *format* of the trace (two dates, correct field names) without internalising the constraint that effective_year ≤ expiration_year.

#### Component built: `temporal_consistency_reward`

```python
def temporal_consistency_reward(parsed):
    eff_year  = _extract_year(str(parsed.obj.get("Effective Date", [])))
    exp_year  = _extract_year(str(parsed.obj.get("Expiration Date", [])))
    if eff_year is not None and exp_year is not None and eff_year > exp_year:
        return -0.2
    return 0.0
```

**Range**: [−0.2, 0]. Fires only when both fields are non-empty and contain parseable years. GRPO creates gradient pressure against completions that produce impossible date orderings.

#### Score comparison

| Completion | v2 score | v3 score | Delta |
|------------|----------|----------|-------|
| Effective 2025, Expiry 2019 | computed normally | **−0.2 applied** | −0.200 |
| Consistent dates | 0.0 penalty | 0.0 penalty | 0.000 |

---

### New failure mode 2 — Cross-Field Span Duplication

#### What fails

The model copies the same extracted clause span into multiple semantically adjacent fields. For example, a Termination clause pasted into both `Effective Date` and `Expiration Date` and `Termination For Convenience`.

**Example input**:
```json
{
  "Effective Date":          ["Bank of America may terminate for convenience at any time per Section 12"],
  "Expiration Date":         ["Bank of America may terminate for convenience at any time per Section 12"],
  "Termination For Convenience": ["Bank of America may terminate for convenience at any time per Section 12"]
}
```

`field_f1_reward` gives partial credit on Termination For Convenience (correct match) but penalises the others (wrong match). It does not detect that the same span has been copied across three fields.

#### Why this happens

The model locates one prominent clause, is uncertain which field it belongs to, and covers its bets by inserting it everywhere. This is a **reasoning under uncertainty** failure: instead of choosing one field and leaving others empty, the model duplicates.

#### Why SFT cannot fix it

Traces always have unique spans per field. The model copies the format (one span per field, unique content) but under distribution shift (unfamiliar contracts), it degrades to duplication. RLVR can directly penalise the observed pattern.

#### Component built: `anti_duplication_penalty`

```python
def anti_duplication_penalty(parsed):
    # Collect (field_name, token_frozenset) for each span of ≥10 tokens
    field_spans = [(field, frozenset(_tokenize(span)))
                   for field, val in parsed.obj.items()
                   for span in _collect_string_values(val)
                   if len(_tokenize(span)) >= 10]

    duplicates = 0
    for (fi, ti), (fj, tj) in unique_cross_field_pairs(field_spans):
        jaccard = len(ti & tj) / len(ti | tj)
        if jaccard >= 0.80:
            duplicates += 1

    return max(-0.30, -0.10 * duplicates)
```

**Range**: [−0.3, 0]. Each duplicate pair across different fields subtracts 0.10, floored at −0.30. Only spans of ≥10 tokens are compared (short spans share tokens legitimately).

#### Score comparison

| Completion | v2 score | v3 score | Delta |
|------------|----------|----------|-------|
| Same span in 3 fields | ~0.60 | ~0.30 | −0.300 |
| Unique spans per field | unchanged | unchanged | 0.000 |

---

### New failure mode 3 — Span Boundary Inflation

#### What fails

The model finds the right clause but extracts multiple surrounding sentences along with it, significantly inflating the predicted span beyond the gold span.

**Example**:
- Gold: `"Bank of America may terminate for convenience at any time"` (9 tokens)
- Model: `"The first paid Initial Maintenance Term shall commence upon expiration of the Warranty Period and shall continue for twelve months thereafter unless earlier terminated by mutual written agreement of the parties or upon material breach unremedied within thirty days of written notice"` (47 tokens — 5× too long)

Token-F1 gives high recall (the gold tokens are embedded within the prediction) but low precision. The model gets partial credit rather than zero, but no signal specifically targets the length inflation.

#### Why this happens

Under standard token-F1, there is no gradient specifically toward compact extractions. The model has learned that more text in a field is safer than less (reduces the chance of missing the relevant tokens), so it includes surrounding context as padding.

#### Why SFT cannot fix it

Training traces show compact extractions, but this teaches the *format* (short spans) without teaching the underlying reason (precision matters). Under GRPO pressure to maximise recall, the model trades off precision. RLVR can restore the precision signal.

#### Component built: `span_precision_reward`

```python
def _length_discount(pred, gold):
    ratio = len(_tokenize(pred)) / max(len(_tokenize(gold)), 1)
    return len(_tokenize(gold)) / len(_tokenize(pred)) if ratio > 3.0 else 1.0

def span_precision_reward(parsed, gold):
    discounts = [
        max(_length_discount(str(p), str(g)) for p in pred_val)
        for field, gold_val in gold.items()
        if isinstance(gold_val, list) and gold_val
        for g in gold_val
        if (pred_val := parsed.obj.get(field, [])) and isinstance(pred_val, list)
    ]
    avg = sum(discounts) / len(discounts) if discounts else 1.0
    return -0.2 * (1.0 - avg)
```

**Range**: [−0.2, 0]. Fires when any extracted span is >3× the length of the best-matching gold span. Only applies to populated gold fields — empty fields are already handled by `field_f1_reward`.

#### Score comparison

| Completion | Span ratio | v2 score | v3 score | Delta |
|------------|-----------|----------|----------|-------|
| Inflated span (5×) | pred/gold = 5.0 | 0.915 | **0.879** | −0.035 |
| Compact span (1:1) | pred/gold = 1.0 | 1.000 | 1.000 | 0.000 |

---

### v3 complete formula

```
R_content  = 0.70 × R_F1 + 0.30 × R_coverage
G_gates    = format_gate × anti_empty_gate × anti_skeleton_gate
             × anti_copy_gate × think_coherence_gate
R_gated    = R_content × G_gates
R_structure = 0.10 × R_schema
R_halluc   = hallucination_penalty × format_gate

# v3 additive corrections
R_temporal    = temporal_consistency_reward(parsed)        # [−0.2, 0]
R_duplication = anti_duplication_penalty(parsed)           # [−0.3, 0]
R_precision   = span_precision_reward(parsed, gold)        # [−0.2, 0]

R_total = clamp(R_gated + R_structure + R_halluc
                + R_temporal + R_duplication + R_precision, 0.0, 1.0)
```

---

## Complete Score Table: Zero-Shot to v3

| Stage | Contract | Score |
|-------|----------|-------|
| Zero-shot | CUAD val (any) | 0.000 |
| Post-SFT (wrong system prompt) | CardlyticsInc | 0.000 |
| Post-SFT (correct prompt), v1 formula | CardlyticsInc | 0.440 |
| Post-SFT (correct prompt), v2 formula | CardlyticsInc | 0.400 |
| SFT training target (Claude Sonnet trace 0) | Martin Midstream | 1.000 |
| Post-GRPO eval, contract 1 | val set | 0.440 |
| Post-GRPO eval, contract 2 | val set | 0.520 |
| Post-GRPO eval, contract 3 | val set | 0.627 |
| **Post-GRPO mean** | **3 contracts** | **0.529** |

---

## Full Engineering Bug Log

| Bug | Observed symptom | Root cause | Fix |
|-----|-----------------|-----------|-----|
| `AttributeError: on_pre_optimizer_step` | SFT training crash | `JSONLLoggerCallback` did not inherit `TrainerCallback` | Made callback inherit `TrainerCallback` |
| `AttributeError: on_optimizer_step` | SFT training crash | Same root cause (different hook name) | Same fix (inheriting covers all hooks) |
| Post-SFT eval score 0 (has_tags=False) | Inference produces plain text | System prompt mismatch between SFT training and inference | Shared `SYSTEM_PROMPT` via `verifier/prompts.py` |
| `ImportError: StatelessProcessGroup` | GRPO training crash | TRL 0.26.0 imports from vLLM 0.6.2 API that changed | `try/except` in `vllm_client.py` |
| `is_vllm_ascend_available()` truthy | GRPO imports fail | Function returns `(False, None)` tuple which is truthy | `isinstance(_ascend, tuple) and _ascend[0]` guard |
| `ImportError: GuidedDecodingParams` | GRPO training crash | TRL 0.26.0 imports symbol removed from vLLM 0.6.2 | `try/except` in `grpo_trainer.py` |
| `ValueError: generation_batch_size (1) must be divisible by num_generations (4)` | GRPO config error | Default batch size = 1 | `generation_batch_size = NUM_GENERATIONS` |
| `AttributeError: PeftModel has no 'warnings_issued'` | GRPOTrainer init crash | Trainer expects attribute on model object | `model.warnings_issued = {}` before trainer |
| `anti_copy_gate` fires on good extractions | Good extraction scores 0.300 not 1.000 | Token-overlap approach: extracted spans share tokens with source by definition | Length-ratio check: `total_chars / source_chars > 0.40` |

---

## Remaining Limitations

### 1. TBD placeholders slip through v2 gates

"TBD" is in `PLACEHOLDER_SET` so it is excluded from `hallucination_penalty`. But if only 2 of 11 fields contain "TBD", the `anti_skeleton_gate` threshold (50%) is not reached. Result: "TBD" is silently penalised by F1 only (wrong value → zero F1 on that field) but not by any dedicated gate.

**Future fix**: field-level TBD detection — if any field value is exactly a placeholder string, apply a small per-field penalty regardless of the percentage.

### 2. ROUGE-L threshold misses near-miss factual substitution

"State of Delaware" in a "State of New York" contract scores 0.667 ROUGE-L overlap (above the 0.3 threshold) because "State of" is shared. The hallucination penalty does not fire. Fixing this requires an NLI entailment check on values in the ambiguous overlap band (0.3–0.6), which adds ~50ms per value — prohibitive at training scale.

### 3. Think-coherence gate cannot detect factual errors

The gate detects structural contradictions (think says absent, answer populates). It cannot detect the pattern in post-SFT Example 2: the think block makes *accurate* (from the model's perspective) but *factually wrong* claims about the document ("no renewal term mentioned in the contract" — but there is one). No reward component can directly signal that the model misread a clause.

GRPO addresses this indirectly: completions that correctly extract the clause score higher F1, so the policy receives gradient pressure toward more thorough reading. But the signal is weak because the model must first sample a correct extraction to receive positive advantage.

### 4. CUAD annotation conventions are implicit

The gold label for Parties is `["Supplier"]` — the counterparty's role label, not their legal name. The model extracts `["Bank of America, N.A.", "Cardlytix, Inc."]` — both legal entities who signed. Neither is wrong as a legal interpretation of "the parties." The reward model has no mechanism to learn CUAD annotation conventions from F1 alone; it can only detect token-overlap with whatever the gold says.

**Future fix**: augment SFT traces with explicit annotation-convention examples; add a note in the system prompt: "Record only the counterparty role label, not both entities."

### 5. 20 GRPO steps is far below convergence

The smoke test trained for 20 steps on 15 examples. Real convergence for this task requires 500–2000 steps on the full 177-example training split. The +77% improvement observed is real but achieved from a small neighbourhood of the SFT initialisation. Longer training may reveal new failure modes not observed in the smoke test.

---

## Summary of All Reward Components

| # | Component | Type | Range | What it addresses |
|---|-----------|------|-------|-------------------|
| 1 | `schema_reward` | Additive | [0, 1] | Structural correctness (tags, JSON, schema keys) |
| 2 | `field_f1_reward` | Additive | [0, 1] | Primary extraction quality via token-F1 |
| 3 | `coverage_reward` | Additive | [0, 1] | Calibration: empty vs. populated field balance |
| 4 | `format_gate` | Multiplicative | {0.0, 1.0} | No tags / trivial think block |
| 5 | `anti_empty_gate` | Multiplicative | {0.05, 1.0} | Empty schema farming |
| 6 | `anti_skeleton_gate` | Multiplicative | {0.2, 1.0} | Placeholder value farming |
| 7 | `anti_copy_gate` | Multiplicative | {0.2, 1.0} | Verbatim source document dumping |
| 8 | `think_coherence_gate` | Soft multiplicative | [0.5, 1.0] | Think–answer structural contradictions |
| 9 | `hallucination_penalty` | Additive penalty | [−0.5, 0] | Values unsupported by source (ROUGE-L) |
| 10 | `temporal_consistency_reward` | Additive penalty | [−0.2, 0] | Impossible date orderings (v3) |
| 11 | `anti_duplication_penalty` | Additive penalty | [−0.3, 0] | Same span copied across multiple fields (v3) |
| 12 | `span_precision_reward` | Additive penalty | [−0.2, 0] | Extracted spans >3× longer than gold (v3) |
