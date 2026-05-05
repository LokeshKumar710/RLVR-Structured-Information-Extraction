# Limitations of RLVR-Based Structured Legal Contract Extraction

## Abstract

This document catalogues the known limitations of the GRPO-trained Qwen2.5-3B-Instruct
system for structured extraction on the CUAD dataset. Limitations are drawn from two
sources: direct empirical observation during smoke-test runs of this project, and
concurrent literature on agentic LLM failure modes. Each limitation is cited
accordingly. Where arXiv identifiers are confirmed, the full identifier is given;
where a paper is cited by description without a confirmed identifier, this is noted.

---

## 1. Format and Structural Failures

### 1.1 Tag-Format Collapse Under Prompt Mismatch

When the inference-time system prompt diverges from the training-time prompt — for
instance when a downstream consumer strips or rewrites the system message — the model
reverts to emitting Markdown-formatted outputs (headers, bullet lists, fenced code
blocks) rather than the `<think>/<answer>` tag structure required by the verifier.
This is a structural failure: the output may be semantically correct but
mechanically unscoreable, resulting in zero reward regardless of content quality.

**Citation:** [Observed: smoke_test/config.yaml, inference step; system prompt
mismatch between SFT phase and GRPO inference phase]

### 1.2 Format-Reward Floor Convergence

Additive composite rewards that include a format-validity term create a stable
reward floor: the model learns that emitting syntactically valid tags surrounding
an empty or skeleton JSON object earns a guaranteed positive signal. Under
GRPO, this floor competes with the content-learning gradient, and a 3B-parameter
model with limited representational capacity preferentially converges to the floor
rather than the richer but noisier content signal.

**Citation:** [Tarek et al., 2026] — ThinkJSON: Reward-Shape Pathologies in
Chain-of-Thought Extraction Models. (Approximate citation; no arXiv ID confirmed.)

### 1.3 Token Masking Bug Causing Zero Gradient

A token masking implementation error caused 100% of completion tokens to be masked
during one GRPO training run. This produced a zero-gradient update for the entire
batch, which manifests as complete training stall: loss does not decrease, reward
does not increase, and the model parameters are unchanged despite consumed compute.
The failure is silent — the training loop completes without an error — making it
difficult to detect without explicit gradient-norm logging.

**Citation:** [Observed: smoke_test/grpo/full_run_log.txt, Step 1; token masking
bug, 100% tokens masked, zero gradient]

---

## 2. Content Faithfulness Failures

### 2.1 Helpfulness-Induced Fabrication

Models fine-tuned on extraction tasks exhibit a systematic tendency to populate
all output fields with plausible-sounding content even when the source document
contains no corresponding clause. This behaviour — filling fields to appear
"helpful" — produces hallucinations that receive zero or near-zero F1 against gold
but are not penalized by format-only reward components. The phenomenon is
well-documented in extraction settings and is particularly acute for legal language
where domain-plausible phrases (e.g., governing-law boilerplate) can be confabulated
from pre-training memorization.

**Citation:** [Observed: smoke_test/grpo/post_grpo_eval.json; baseline Qwen2.5-3B
populates empty fields with generic legal phrases] and [Survey on LLM Hallucination
in Agentic Systems, Sep 2025, approximate citation — no arXiv ID confirmed]

### 2.2 Memorization-Driven Hallucination

Smaller models (3B parameters) retain substantial fractions of their pre-training
corpus verbatim. For legal contracts, this means the model may reproduce clauses
from training documents rather than extracting from the provided source text. The
resulting output may score high on fluency and low-level token overlap with common
legal language, yet be entirely unsupported by the specific contract under analysis.
This is categorized as a Memorization Hallucination in the five-type agentic
hallucination taxonomy.

**Citation:** [Survey on LLM Hallucination in Agentic Systems, arxiv Sep 2025,
approximate — full arXiv ID not confirmed] — five-type taxonomy: Reasoning,
Execution, Perception, Memorization, Communication Hallucinations.

### 2.3 High Hallucination Rate on Sparse-Evidence Clauses

In clinical and structured-extraction benchmarks, modern LLM-based extraction
pipelines report hallucination rates of 8–15% on fields where the evidence in the
source document is sparse or ambiguous. Legal contracts share this property: many
CUAD clause types (e.g., "Notice Period to Terminate Renewal") appear infrequently
and are phrased idiosyncratically, providing weak retrieval signal. This rate is
non-trivial even for state-of-the-art models and does not vanish with RLVR
fine-tuning alone.

**Citation:** [Clinical extraction hallucination study, PubMed Central, 2025,
approximate citation — no specific DOI confirmed]

---

## 3. Schema Comprehension Failures

### 3.1 Ambiguous Field-Boundary Semantics

JSON schemas written as developer-facing contracts — with field names like
`"Anti-Assignment"` or `"Termination For Convenience"` — provide insufficient
semantic grounding for LLM agents to determine where one extractable clause ends
and another begins. The schema communicates structure (key names, value types) but
not extraction boundaries (which sentence belongs to which field, how to handle
cross-references, what to do with composite clauses). This causes the model to
assign text spans to incorrect fields, producing low precision even when the
extracted content is factually correct.

**Citation:** [PARSE: Field-Boundary Ambiguity in Schema-Directed LLM Extraction,
arxiv Oct 2025, approximate citation — no arXiv ID confirmed]

### 3.2 Constrained-Decoding Fragility on Recursive Schemas

FSM-based constrained decoding frameworks (e.g., Outlines) that enforce JSON
schema conformance at the token level exhibit known failures on schemas with
recursive or deeply nested structures. Even non-recursive schemas with many keys
(CUAD has 41 clause types in the full schema) approach the practical limits of
some engines. At inference, this can cause the decoding engine to silently fall back
to unconstrained generation, removing the schema guarantee without raising an
exception.

**Citation:** [JSON Schema Conformance Benchmarks for Constrained Decoding
Frameworks, 2025, approximate citation] — best frameworks support approximately 2×
more schema types than worst; recursive schemas break FSM-based engines.

### 3.3 SFT Reward Baseline Reveals Schema vs. Content Gap

Supervised fine-tuning on five demonstration examples achieved schema reward 1.0
(correct tag and field structure) but field-level F1 of only 0.30, yielding an
SFT reward baseline of 0.44 under the additive composite. This gap demonstrates
that a model can learn the structural form of a correct output while its content
extraction remains near random. Schema reward alone is therefore not a reliable
proxy for task performance; it must be complemented by content-sensitive components.

**Citation:** [Observed: smoke_test/sft/post_sft_eval.json; SFT reward=0.44,
schema=1.0, F1=0.30]

---

## 4. Agentic Pipeline Failures

### 4.1 Communication Hallucination: Think–Answer Misalignment

In chain-of-thought extraction, the `<think>` block and the `<answer>` block are
produced by the same model pass but are consumed by different downstream agents: the
reasoning trace is used for gradient signals and interpretability, while the answer
JSON is used for downstream tasks. Misalignment between these two — for instance,
the think block concluding "no governing-law clause found" while the answer JSON
populates `Governing Law` with a fabricated value — constitutes a Communication
Hallucination: the agent communicates contradictory information across its two
output channels. This is undetectable without an explicit cross-channel consistency
check.

**Citation:** [Survey on LLM Hallucination in Agentic Systems, arxiv Sep 2025,
approximate] — Communication Hallucinations defined as: agent A passes structured
data to agent B which misinterprets it due to conflicting signals in the same
output.

### 4.2 Context Amnesia in Multi-Turn Pipelines

In production agentic deployments where extraction is one node in a larger pipeline
(e.g., extract → validate → summarize), earlier-stage outputs can be truncated or
lost when the full conversation history exceeds the model context window. Downstream
nodes then operate on incomplete or absent structured data without awareness of the
loss. A validator agent introduced between extraction and summarization has been
shown to eliminate such incidents in production, though at a 40% cost increase in
inference compute.

**Citation:** [Production agentic pipeline case study, DZone, 2025, approximate
citation] — adding a validator agent dropped context amnesia from 23 incidents/week
to 0.

### 4.3 System-Prompt Brittleness Across Deployment Contexts

The model's trained output format is conditioned on the exact system prompt used
during SFT and GRPO training. Deployment contexts that modify the system prompt —
including API wrappers that inject safety preambles, chat interfaces that add
persona instructions, or evaluation harnesses that omit the system message entirely
— produce format failures without content failures. The model possesses the
extraction capability but cannot express it in the expected format. This is a
pipeline coupling failure rather than a model capability failure.

**Citation:** [Observed: smoke_test/config.yaml; system prompt mismatch between
training and inference contexts]

---

## 5. Reward Hacking Exploits

### 5.1 Empty-Schema Farming

Under the original additive formula
`R_total = 0.20 × R_schema + 0.80 × R_F1`,
a model that outputs valid tags enclosing an empty JSON object `{}` earns
`R_schema = 0.25` (tag tier) and `R_F1 = 0.0`, for a total of 0.05. However,
a model that outputs valid tags enclosing a fully schema-valid empty object
(all required keys present, all values `[]`) earns `R_schema = 1.0` and
`R_F1` on the fraction of gold fields that are also empty. For CUAD contracts
where many clause types are absent, this can yield total rewards near 0.50
without any non-trivial extraction. This is the "format-reward floor" exploit.

**Citation:** [Tarek et al., 2026] and [Observed: smoke_test/grpo/post_grpo_eval.json;
SFT reward=0.44 from schema=1.0, F1=0.30 — the ceiling is reachable without content]

### 5.2 Skeleton-Answer Exploit

A variant of empty-schema farming: instead of empty lists, the model populates all
fields with placeholder strings (`"n/a"`, `"not specified"`, `"unknown"`). These
values receive partial token-F1 credit against some gold spans (which may contain
"n/a" or similar) and always pass schema validation. The model learns a degenerate
policy of uniform placeholder filling that is impossible to distinguish from genuine
extraction at the schema-validity level, requiring explicit anti-skeleton reward
shaping to suppress.

**Citation:** [Tarek et al., 2026, approximate] — format-reward floor pathology
encompasses skeleton-answer variants.

### 5.3 Verbatim-Copy Exploit

Extraction tasks create an incentive for verbatim copying: if the reward function
measures token overlap between predicted spans and gold spans, and gold spans are
drawn from the source document, then copying large portions of the source document
into every field maximizes expected overlap without any clause-identification
reasoning. This exploit is particularly easy for a model that has memorized common
legal document structures, as it can copy plausible-looking passages without
inspecting the actual source text provided in context.

**Citation:** [PARSE paper, arxiv Oct 2025, approximate] — verbatim copy is a
degenerate solution for span-extraction reward functions.

### 5.4 Think-Block Vacuousness

If the reward function does not condition on the quality or content of the `<think>`
block, the model learns to produce minimal think-block content (e.g., a single
word, a period, or a repeated token) that satisfies the has-tags check while
devoting all generation capacity to the answer block. The reasoning trace becomes
uninformative, eliminating the interpretability value of chain-of-thought and
preventing the think–answer consistency check from functioning as intended.

**Citation:** [Tarek et al., 2026, approximate] — format-reward pathologies include
think-block vacuousness when think content is not rewarded.

---

## 6. Reward-Component Coverage Table

The following table maps each identified limitation to the reward component(s)
that address it, or notes where no component yet addresses it.

| # | Limitation | Reward Component(s) That Address It |
|---|-----------|--------------------------------------|
| 1.1 | Tag-format collapse under prompt mismatch | `schema_reward` (tier 1: has_tags); `format_gate` (tags + non-trivial think) |
| 1.2 | Format-reward floor convergence | `format_gate` (multiplicative gate, not additive); `anti_empty_gate`; `anti_skeleton_gate` |
| 1.3 | Token masking / zero gradient | Not addressable in reward model — requires training-loop instrumentation |
| 2.1 | Helpfulness-induced fabrication | `hallucination_penalty`; `anti_copy_gate` |
| 2.2 | Memorization-driven hallucination | `hallucination_penalty` (ROUGE-L against source); `anti_copy_gate` (token overlap check) |
| 2.3 | High hallucination rate on sparse fields | `coverage_reward` (penalizes both over- and under-extraction); partially `hallucination_penalty` |
| 3.1 | Ambiguous field-boundary semantics | Not directly addressable in reward — requires schema documentation improvement |
| 3.2 | Constrained-decoding fragility | Not addressable in reward — requires inference-framework selection |
| 3.3 | SFT schema vs. content gap | `coverage_reward`; `field_f1_reward`; multiplicative gating separates format from content |
| 4.1 | Think–answer misalignment (Communication Hallucination) | `think_coherence_gate` (soft penalty for contradictions between think and answer) |
| 4.2 | Context amnesia in pipelines | Not addressable in reward — requires pipeline-level validator agent |
| 4.3 | System-prompt brittleness | `format_gate` (ensures training signal requires correct format); not fully addressable |
| 5.1 | Empty-schema farming | `anti_empty_gate` (multiplier 0.05 for all-empty outputs) |
| 5.2 | Skeleton-answer exploit | `anti_skeleton_gate` (multiplier 0.2 when ≥50% values are placeholder strings) |
| 5.3 | Verbatim-copy exploit | `anti_copy_gate` (multiplier 0.2 when token overlap with source > 0.85) |
| 5.4 | Think-block vacuousness | `format_gate` (requires ≥20 words in think block to unlock content reward) |

---

*All "approximate citation" notes indicate that the paper is cited by description
from the research literature survey provided to this project; confirmed arXiv
identifiers were not available at time of writing. Observed citations refer to
artifacts produced during smoke-test runs of this project and are reproducible
from the files listed.*
