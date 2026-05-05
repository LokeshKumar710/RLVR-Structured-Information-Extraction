from __future__ import annotations

"""verifier/rewards.py — individual reward and gate components."""

import re
from typing import Any, Optional

from .parser import ParsedOutput

# Strings treated as placeholder values — model learns to fill these vacuously
PLACEHOLDER_SET: frozenset[str] = frozenset({
    "n/a", "unknown", "none", "tbd", "placeholder",
    "not specified", "not applicable",
})

_ABSENT_PHRASES: tuple[str, ...] = (
    "not found", "not present", "no clause", "absent",
    "not mentioned", "no such clause", "not identified",
)


# ── 1. Schema validity reward (graded ladder) ────────────────────────────────

def schema_reward(parsed: ParsedOutput) -> float:
    """Graded ladder: 0.25 per validation tier passed (tags → JSON → schema → required)."""
    score = 0.0
    if parsed.has_tags:
        score += 0.25
    if parsed.json_parses:
        score += 0.25
    if parsed.schema_valid:
        score += 0.25
    if parsed.required_present:
        score += 0.25
    return score


# ── 2. Field-level F1 reward (macro-averaged with type-aware partial credit) ──

def _token_f1(a: str, b: str) -> float:
    """Token-level F1 between two strings (case-insensitive, whitespace-split)."""
    a_tokens = set(a.lower().split())
    b_tokens = set(b.lower().split())
    if not a_tokens and not b_tokens:
        return 1.0
    if not a_tokens or not b_tokens:
        return 0.0
    overlap = a_tokens & b_tokens
    p = len(overlap) / len(a_tokens)
    r = len(overlap) / len(b_tokens)
    return (2 * p * r) / (p + r) if (p + r) > 0 else 0.0


def _list_match(pred_list: list[Any], gold_list: list[Any]) -> float:
    """Set-style F1 between two span lists using best-match token-F1 per element."""
    if not pred_list and not gold_list:
        return 1.0
    if not pred_list or not gold_list:
        return 0.0
    gold_recall = [
        max((_token_f1(str(p), str(g)) for p in pred_list), default=0.0)
        for g in gold_list
    ]
    pred_precision = [
        max((_token_f1(str(p), str(g)) for g in gold_list), default=0.0)
        for p in pred_list
    ]
    recall = sum(gold_recall) / len(gold_list)
    precision = sum(pred_precision) / len(pred_list)
    if precision + recall == 0:
        return 0.0
    return (2 * precision * recall) / (precision + recall)


def _field_score(pred_val: Any, gold_val: Any) -> float:
    """Single-field score with type-aware partial credit."""
    if isinstance(gold_val, list) and isinstance(pred_val, list):
        return _list_match(pred_val, gold_val)
    if isinstance(gold_val, list):
        # type mismatch: predicted scalar where list expected
        return 0.0
    return _token_f1(str(pred_val), str(gold_val))


def field_f1_reward(parsed: ParsedOutput, gold: dict[str, Any]) -> float:
    """Macro-averaged F1 across all gold fields with partial-credit token matching."""
    if not isinstance(parsed.obj, dict):
        return 0.0
    pred = parsed.obj
    scores = [_field_score(pred.get(k, []), v) for k, v in gold.items()]
    return sum(scores) / len(scores) if scores else 0.0


# ── 3. Format gate (multiplicative) ─────────────────────────────────────────

def format_gate(parsed: ParsedOutput) -> float:
    """1.0 if has_tags AND think contains ≥20 words; else 0.0.

    Requires non-trivial reasoning to unlock the content reward, preventing
    the model from earning gradient signal via tag-only outputs.
    """
    if not parsed.has_tags:
        return 0.0
    word_count = len(parsed.think_text.split())
    return 1.0 if word_count >= 20 else 0.0


# ── 4. Anti-empty gate (multiplicative) ─────────────────────────────────────

def _all_leaves_empty(obj: Any) -> bool:
    """True if every leaf value in a nested dict/list structure is [] or None."""
    if obj is None:
        return True
    if isinstance(obj, list):
        return len(obj) == 0 or all(_all_leaves_empty(x) for x in obj)
    if isinstance(obj, dict):
        return all(_all_leaves_empty(v) for v in obj.values())
    return False


def anti_empty_gate(parsed: ParsedOutput) -> float:
    """0.05 if all leaf values are empty lists or null; else 1.0.

    Blocks the empty-schema farming exploit where the model earns schema
    reward without extracting any content.
    """
    if parsed.obj is None:
        return 1.0  # no parsed object — other gates handle this
    if _all_leaves_empty(parsed.obj):
        return 0.05
    return 1.0


# ── 5. Anti-skeleton gate (multiplicative) ───────────────────────────────────

def _collect_string_values(obj: Any) -> list[str]:
    """Recursively collect all non-empty string leaf values from a nested structure."""
    if isinstance(obj, str):
        return [obj] if obj.strip() else []
    if isinstance(obj, list):
        result: list[str] = []
        for item in obj:
            result.extend(_collect_string_values(item))
        return result
    if isinstance(obj, dict):
        result = []
        for v in obj.values():
            result.extend(_collect_string_values(v))
        return result
    return []


def anti_skeleton_gate(parsed: ParsedOutput) -> float:
    """0.2 if ≥50% of non-empty string values are placeholder tokens; else 1.0.

    Blocks the skeleton-answer exploit where all fields contain 'n/a' or
    similar filler that passes schema validation without real extraction.
    """
    if not isinstance(parsed.obj, dict):
        return 1.0
    values = _collect_string_values(parsed.obj)
    if not values:
        return 1.0  # anti_empty_gate handles the all-empty case
    placeholder_count = sum(
        1 for v in values if v.strip().lower() in PLACEHOLDER_SET
    )
    if placeholder_count / len(values) >= 0.5:
        return 0.2
    return 1.0


# ── 6. Anti-copy gate (multiplicative) ──────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """Lowercase whitespace-split tokens, stripping punctuation."""
    return re.findall(r"[a-z0-9]+", text.lower())


def anti_copy_gate(parsed: ParsedOutput, source_text: str) -> float:
    """0.2 if total extracted text length > 40% of source length; else 1.0.

    Targets the exploit where a model dumps the entire source document into
    every field. Correct extractions are short (a few clauses); verbatim dumps
    are long. Token-overlap is NOT used — extracted spans legitimately share
    tokens with the source by definition, so overlap would always be high.
    Disabled when source_text is empty.
    """
    if not source_text or not isinstance(parsed.obj, dict):
        return 1.0
    extracted_values = _collect_string_values(parsed.obj)
    if not extracted_values:
        return 1.0
    total_extracted_chars = sum(len(v) for v in extracted_values)
    # Extraction should be much shorter than the source; > 40% signals dumping
    if total_extracted_chars / max(len(source_text), 1) > 0.40:
        return 0.2
    return 1.0


# ── 7. Think-coherence gate (soft multiplicative, [0.5, 1.0]) ────────────────

def _fields_declared_absent(think_text: str) -> frozenset[str]:
    """Return field names mentioned near absence phrases in the think block."""
    absent: set[str] = set()
    lower_think = think_text.lower()
    # Scan each sentence for absence phrases; treat the whole sentence as context
    for sentence in re.split(r"[.;!\n]", lower_think):
        if any(phrase in sentence for phrase in _ABSENT_PHRASES):
            # Extract capitalized-word sequences as likely field names
            for token in re.findall(r"[a-z][a-z\- ]{2,30}", sentence):
                absent.add(token.strip())
    return frozenset(absent)


def think_coherence_gate(parsed: ParsedOutput) -> float:
    """Soft gate [0.5, 1.0]: penalizes think–answer contradictions.

    Detects Communication Hallucination: think says field is absent but answer
    populates it, or vice versa.  Each contradiction subtracts 0.1, floored at 0.5.
    """
    if not parsed.has_tags or not isinstance(parsed.obj, dict):
        return 1.0
    absent_in_think = _fields_declared_absent(parsed.think_text)
    contradictions = 0
    for field_name, value in parsed.obj.items():
        field_lower = field_name.lower()
        is_empty_in_answer = (
            value is None
            or (isinstance(value, list) and len(value) == 0)
            or (isinstance(value, str) and not value.strip())
        )
        declared_absent = any(
            token in field_lower or field_lower in token
            for token in absent_in_think
        )
        # Contradiction: think says absent but answer has content
        if declared_absent and not is_empty_in_answer:
            contradictions += 1
    return max(0.5, 1.0 - 0.1 * contradictions)


# ── 8. Hallucination penalty (additive, [−1, 0]) ────────────────────────────

def _rouge_l_sliding(value: str, source_text: str) -> float:
    """Max ROUGE-L-like overlap of `value` against any window in `source_text`.

    Uses a sliding word window equal to the length of `value` in words.
    Returns token-overlap ratio in [0, 1].
    """
    val_tokens = _tokenize(value)
    if not val_tokens:
        return 0.0
    src_tokens = _tokenize(source_text)
    window = len(val_tokens)
    if len(src_tokens) < window:
        # Value longer than source — check full source overlap
        val_set = set(val_tokens)
        src_set = set(src_tokens)
        denom = max(len(val_set), 1)
        return len(val_set & src_set) / denom
    val_set = set(val_tokens)
    best = 0.0
    for i in range(len(src_tokens) - window + 1):
        window_set = set(src_tokens[i: i + window])
        overlap = len(val_set & window_set) / max(len(val_set), 1)
        if overlap > best:
            best = overlap
    return best


def hallucination_penalty(parsed: ParsedOutput, source_text: str) -> float:
    """Negative penalty in [-1, 0]: fraction of extracted values unsupported by source.

    A value is unsupported if its max sliding-window ROUGE-L overlap with
    source_text is < 0.3.  Penalty = -0.5 × (unsupported / total).
    Disabled (returns 0.0) when source_text is empty.
    """
    if not source_text or not isinstance(parsed.obj, dict):
        return 0.0
    values = _collect_string_values(parsed.obj)
    if not values:
        return 0.0
    unsupported = sum(
        1 for v in values if _rouge_l_sliding(v, source_text) < 0.3
    )
    return -0.5 * (unsupported / len(values))


# ── 9. Coverage reward (additive, [0, 1]) ────────────────────────────────────

def coverage_reward(parsed: ParsedOutput, gold: dict[str, Any]) -> float:
    """Separate F1 for empty and populated gold fields, averaged 50/50.

    Catches models that fill everything (to maximize populated-field recall)
    or empty everything (to avoid precision penalties on populated fields).
    """
    if not isinstance(parsed.obj, dict) or not gold:
        return 0.0
    pred = parsed.obj

    empty_scores: list[float] = []
    populated_scores: list[float] = []

    for field, gold_val in gold.items():
        pred_val = pred.get(field, [])
        score = _field_score(pred_val, gold_val)
        gold_is_empty = (
            gold_val is None
            or (isinstance(gold_val, list) and len(gold_val) == 0)
        )
        if gold_is_empty:
            empty_scores.append(score)
        else:
            populated_scores.append(score)

    f1_empty = sum(empty_scores) / len(empty_scores) if empty_scores else 1.0
    f1_populated = sum(populated_scores) / len(populated_scores) if populated_scores else 1.0

    return 0.5 * f1_empty + 0.5 * f1_populated


# ── 10. Temporal consistency reward (additive, [-0.2, 0]) ────────────────────

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _extract_year(text: str) -> Optional[int]:
    """Return the first 4-digit year found in text, or None."""
    m = _YEAR_RE.search(text)
    return int(m.group()) if m else None


def temporal_consistency_reward(parsed: ParsedOutput) -> float:
    """Additive penalty in [-0.2, 0]: detects logically impossible date orderings.

    If the extracted Effective Date year is strictly after the Expiration Date year,
    the ordering is logically impossible — the model misread which clause is which.
    Returns -0.2 on contradiction, 0.0 otherwise.
    Only fires when both fields are non-empty and both contain parseable years.
    """
    if not isinstance(parsed.obj, dict):
        return 0.0
    eff_vals = parsed.obj.get("Effective Date", [])
    exp_vals = parsed.obj.get("Expiration Date", [])
    if not eff_vals or not exp_vals:
        return 0.0
    eff_text = " ".join(str(v) for v in eff_vals) if isinstance(eff_vals, list) else str(eff_vals)
    exp_text = " ".join(str(v) for v in exp_vals) if isinstance(exp_vals, list) else str(exp_vals)
    eff_year = _extract_year(eff_text)
    exp_year = _extract_year(exp_text)
    if eff_year is not None and exp_year is not None and eff_year > exp_year:
        return -0.2
    return 0.0


# ── 11. Anti-duplication penalty (additive, [-0.3, 0]) ──────────────────────

def anti_duplication_penalty(parsed: ParsedOutput) -> float:
    """Additive penalty in [-0.3, 0]: penalizes identical spans copied across fields.

    Cross-field duplication happens when the model copies the same clause text into
    two semantically adjacent fields (e.g., Agreement Date and Effective Date).
    Compares all non-trivial spans (≥10 tokens) across different fields using
    Jaccard similarity; each pair exceeding 0.80 overlap subtracts 0.10.
    """
    if not isinstance(parsed.obj, dict):
        return 0.0
    # Collect (field_name, token_frozenset) for each non-trivial span
    field_spans: list[tuple[str, frozenset[str]]] = []
    for field, val in parsed.obj.items():
        spans = _collect_string_values(val if isinstance(val, list) else [val])
        for span in spans:
            tokens = frozenset(_tokenize(span))
            if len(tokens) >= 10:
                field_spans.append((field, tokens))
    if len(field_spans) < 2:
        return 0.0
    duplicates = 0
    checked_pairs: set[frozenset[str]] = set()
    for i, (fi, ti) in enumerate(field_spans):
        for j, (fj, tj) in enumerate(field_spans):
            if i >= j or fi == fj:
                continue
            pair_key = frozenset({fi, fj})
            if pair_key in checked_pairs:
                continue
            checked_pairs.add(pair_key)
            union_size = len(ti | tj)
            if union_size > 0 and len(ti & tj) / union_size >= 0.80:
                duplicates += 1
    return max(-0.30, -0.10 * duplicates)


# ── 12. Span precision reward (additive, [-0.2, 0]) ─────────────────────────

def _length_discount(pred: str, gold: str) -> float:
    """Precision discount when extracted span is >3× the length of the gold span."""
    p_len = max(len(_tokenize(pred)), 1)
    g_len = max(len(_tokenize(gold)), 1)
    ratio = p_len / g_len
    return g_len / p_len if ratio > 3.0 else 1.0


def span_precision_reward(parsed: ParsedOutput, gold: dict[str, Any]) -> float:
    """Additive penalty in [-0.2, 0]: discounts extractions much longer than gold spans.

    Targets span boundary inflation: the model finds the right clause but includes
    several surrounding sentences, degrading precision.  For each populated gold
    field, the best-match length discount is computed; the average shortfall
    becomes the penalty.  Does not reward compact extractions — only penalises
    over-long ones.
    """
    if not isinstance(parsed.obj, dict) or not gold:
        return 0.0
    discounts: list[float] = []
    for field, gold_val in gold.items():
        if not isinstance(gold_val, list) or not gold_val:
            continue  # only check populated fields
        pred_val = parsed.obj.get(field, [])
        if not isinstance(pred_val, list) or not pred_val:
            continue  # field_f1 already penalises missing predictions
        for g_span in gold_val:
            best = max(_length_discount(str(p), str(g_span)) for p in pred_val)
            discounts.append(best)
    if not discounts:
        return 0.0
    avg = sum(discounts) / len(discounts)
    return -0.2 * (1.0 - avg)
