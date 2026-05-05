from __future__ import annotations

"""verifier/composite.py — combines reward and gate components into a single scalar.

Weight rationale
----------------
Content (F1 + coverage) carries 90% of the learnable signal once format gates pass.
- R_F1 (0.70 weight within content): primary extraction quality signal.
- R_coverage (0.30 weight within content): calibration — separately scores empty
  and populated fields so the model cannot game total F1 by predicting all-empty
  or all-populated.

Multiplicative gates (G_gates) collapse content reward to near-zero for outputs that
exploit additive reward floors (empty-schema farming, skeleton answers, verbatim
copying, vacuous think blocks, think–answer contradictions).  Each gate is a float
multiplier, so a single hard failure zeroes the content reward entirely.

Structure reward (R_schema, weight 0.10) is always additive and not gated — it
provides a small gradient signal even before the model has learned to produce correct
content, preventing complete reward starvation in early training.

Hallucination penalty (R_halluc) is gated on format_gate: there is nothing to
penalize when the output has no tags and no extractable values.

Three additive correction penalties (v3 components):
- R_temporal: fires when Effective Date year > Expiration Date year (impossible order).
- R_duplication: fires when the same span (Jaccard ≥0.80) appears in two different fields.
- R_precision: fires when an extracted span is >3× the length of the matched gold span.
Each is bounded and clamped into [0, 1] with the rest of the formula.

Final composite is clamped to [0.0, 1.0].
"""

from typing import Optional

from .parser import parse_output
from .rewards import (
    anti_copy_gate,
    anti_duplication_penalty,
    anti_empty_gate,
    anti_skeleton_gate,
    coverage_reward,
    field_f1_reward,
    format_gate,
    hallucination_penalty,
    schema_reward,
    span_precision_reward,
    temporal_consistency_reward,
    think_coherence_gate,
)

WEIGHTS: dict[str, float] = {
    "f1": 0.70,
    "coverage": 0.30,
    "schema": 0.10,
}


def composite_reward_single(
    completion: str,
    gold: dict,
    schema: Optional[dict] = None,
    source_text: str = "",
    return_components: bool = False,
):
    """Compute composite reward for a single completion.

    Args:
        completion: model output string.
        gold: ground-truth dict.
        schema: optional JSON schema for structural validation.
        source_text: original contract text; enables anti_copy_gate and
            hallucination_penalty when non-empty.
        return_components: if True, return a dict of all components.

    Returns:
        float in [0.0, 1.0], or a dict of components when return_components=True.
    """
    parsed = parse_output(completion, schema)

    # Individual components
    r_schema = schema_reward(parsed)
    r_f1 = field_f1_reward(parsed, gold)
    r_coverage = coverage_reward(parsed, gold)

    # Gates (multiplicative — a single failure zeroes the content reward)
    g_format = format_gate(parsed)
    g_anti_empty = anti_empty_gate(parsed)
    g_anti_skeleton = anti_skeleton_gate(parsed)
    g_anti_copy = anti_copy_gate(parsed, source_text)
    g_think_coherence = think_coherence_gate(parsed)

    # Content reward — gated to near-zero when any exploit is detected
    r_content = WEIGHTS["f1"] * r_f1 + WEIGHTS["coverage"] * r_coverage
    g_gates = g_format * g_anti_empty * g_anti_skeleton * g_anti_copy * g_think_coherence
    r_gated = r_content * g_gates

    # Structure reward — small, always present, not gated
    r_structure = WEIGHTS["schema"] * r_schema

    # Hallucination penalty — only meaningful when output has parseable content
    r_halluc = hallucination_penalty(parsed, source_text) * g_format

    # v3 additive correction penalties
    r_temporal = temporal_consistency_reward(parsed)
    r_duplication = anti_duplication_penalty(parsed)
    r_precision = span_precision_reward(parsed, gold)

    total = max(0.0, min(1.0, r_gated + r_structure + r_halluc
                         + r_temporal + r_duplication + r_precision))

    if return_components:
        return {
            "total": total,
            "f1": r_f1,
            "coverage": r_coverage,
            "schema": r_schema,
            "format_gate": g_format,
            "anti_empty_gate": g_anti_empty,
            "anti_skeleton_gate": g_anti_skeleton,
            "anti_copy_gate": g_anti_copy,
            "think_coherence_gate": g_think_coherence,
            "hallucination_penalty": r_halluc,
            "temporal_consistency": r_temporal,
            "anti_duplication": r_duplication,
            "span_precision": r_precision,
            "has_tags": parsed.has_tags,
            "json_parses": parsed.json_parses,
            "schema_valid": parsed.schema_valid,
            "parse_error": parsed.parse_error,
        }
    return total


def composite_reward(
    completions: list[str],
    gold: Optional[list[dict]] = None,
    schema: Optional[list[Optional[dict]]] = None,
    source_text: Optional[list[str]] = None,
    **kwargs,
) -> list[float]:
    """Batch reward function — TRL/GRPO-compatible signature.

    TRL passes `completions` plus any dataset columns as aligned keyword args.

    Args:
        completions: list of generated strings.
        gold: list of ground-truth dicts (one per completion).
        schema: list of JSON schemas (one per completion).
        source_text: list of source contract strings (one per completion);
            enables hallucination_penalty and anti_copy_gate when provided.

    Returns:
        List of reward scalars, one per completion.
    """
    n = len(completions)
    if gold is None:
        gold = [{}] * n
    if schema is None:
        schema = [None] * n
    if source_text is None:
        source_text = [""] * n

    return [
        float(composite_reward_single(c, g, s, src, return_components=False))
        for c, g, s, src in zip(completions, gold, schema, source_text)
    ]
