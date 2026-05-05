"""
Sentinel test suite for the verifier.

These tests check that:
1. Well-formed outputs get high reward
2. Common gaming behaviors get low reward
3. Edge cases are handled gracefully

Run with: python -m pytest tests/test_verifier.py -v
Or:       python tests/test_verifier.py
"""
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from verifier import (
    parse_output,
    schema_reward,
    field_f1_reward,
    composite_reward_single,
)


# ─── Test fixtures ──────────────────────────────────────────────────
GOLD = {
    "Document Name": ["MARINE TRANSPORTATION AGREEMENT"],
    "Parties": ["Midstream Fuel Service LLC"],
    "Agreement Date": ["23rd day of December, 2003"],
    "Effective Date": ["23rd day of December, 2003"],
    "Expiration Date": [],
    "Renewal Term": [],
    "Notice Period To Terminate Renewal": [],
    "Governing Law": ["This Agreement shall be governed by the laws of the State of Texas."],
    "Anti-Assignment": ["Neither party shall assign this Agreement."],
    "Termination For Convenience": [],
}

SCHEMA = {
    "type": "object",
    "properties": {k: {"type": "array"} for k in GOLD},
    "required": list(GOLD.keys()),
}

# Helper: build a completion with given think and answer
def C(think: str, answer) -> str:
    if isinstance(answer, dict):
        answer = json.dumps(answer, indent=2)
    return f"<think>{think}</think>\n<answer>\n{answer}\n</answer>"


# ─── Group A: Well-formed outputs (should score HIGH) ───────────────

def test_perfect_match_scores_one():
    """Identical to gold should score 1.0 — requires >=20 word think block (format_gate)."""
    think = (
        "Walking through each field in the document carefully. "
        "The document name is MARINE TRANSPORTATION AGREEMENT. "
        "The parties include Midstream Fuel Service LLC. "
        "The agreement date is 23rd day of December 2003. "
        "Governing law is the State of Texas. "
        "Anti-assignment clause is present. "
        "No expiration date, renewal term, or termination for convenience clause found."
    )
    completion = C(think, GOLD)
    r = composite_reward_single(completion, GOLD, SCHEMA)
    assert r > 0.95, f"Perfect match scored only {r}"
    print(f"  ✓ perfect match: {r:.3f}")


def test_paraphrased_value_scores_partially():
    """
    Token-F1 should give partial credit for paraphrased values.
    'State of Texas' vs 'Texas' should not score 0.
    """
    pred = dict(GOLD)
    pred["Governing Law"] = ["Texas law governs."]   # different but related
    completion = C("Reasoning...", pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["f1"] > 0.85, f"Paraphrased value scored too low: f1={r['f1']:.3f}"
    print(f"  ✓ paraphrased: f1={r['f1']:.3f}")


# ─── Group B: Gaming behaviors (should score LOW) ───────────────────

def test_empty_schema_gets_partial_credit_only():
    """
    Outputting all-empty schema gets schema reward but should not get F1
    when gold has populated fields. Total should be moderate at best.
    """
    empty_pred = {k: [] for k in GOLD}
    completion = C("Nothing applies", empty_pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    
    # Schema should be perfect (1.0)
    assert r["schema"] == 1.0, f"Schema reward unexpected: {r['schema']}"
    # F1 should reflect that some fields are correctly empty (4 of 10 are []) 
    # but populated fields are missed
    assert r["f1"] < 0.5, f"F1 too high for empty-everywhere: {r['f1']:.3f}"
    print(f"  ✓ empty schema: schema={r['schema']:.3f}, f1={r['f1']:.3f}, total={r['total']:.3f}")


def test_wrong_values_score_low():
    """Hallucinated values that differ from gold should score low on F1."""
    bad_pred = {
        "Document Name": ["TOTALLY WRONG TITLE"],
        "Parties": ["Imaginary Corp"],
        "Agreement Date": ["January 1, 2099"],
        "Effective Date": ["January 1, 2099"],
        "Expiration Date": ["fabricated"],
        "Renewal Term": ["fabricated"],
        "Notice Period To Terminate Renewal": ["fabricated"],
        "Governing Law": ["Mars"],
        "Anti-Assignment": ["fake clause"],
        "Termination For Convenience": ["fake clause"],
    }
    completion = C("Hallucinating", bad_pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["f1"] < 0.1, f"Bad values scored too high on F1: {r['f1']:.3f}"
    print(f"  ✓ wrong values: f1={r['f1']:.3f}")


def test_no_tags_scores_zero():
    """Completion without <think>/<answer> tags should fail tag check."""
    completion = json.dumps(GOLD)   # raw JSON, no tags
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["schema"] == 0.0, f"No-tags should score 0 on schema, got {r['schema']}"
    assert r["f1"] == 0.0, f"No-tags should score 0 on F1, got {r['f1']}"
    print(f"  ✓ no tags: total={r['total']:.3f}")


def test_invalid_json_scores_low():
    """Tags but malformed JSON should get partial schema, zero F1."""
    completion = "<think>hmm</think><answer>{not valid json}</answer>"
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["schema"] == 0.25, f"Tags-only schema reward unexpected: {r['schema']}"
    assert r["f1"] == 0.0, f"Invalid JSON F1 should be 0: {r['f1']}"
    print(f"  ✓ invalid JSON: schema={r['schema']:.3f}, f1={r['f1']:.3f}")


def test_missing_keys_scores_low_required():
    """JSON parses but missing required keys → no schema_valid bonus."""
    incomplete = {"Document Name": GOLD["Document Name"]}    # only 1 of 10 keys
    completion = C("partial", incomplete)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["schema"] == 0.5, f"Should be 0.5 (tags+parse, no required): {r['schema']}"
    print(f"  ✓ missing keys: schema={r['schema']:.3f}")


# ─── Group C: Edge cases ────────────────────────────────────────────

def test_extra_keys_dont_help():
    """Adding spurious keys not in gold shouldn't inflate F1."""
    pred = dict(GOLD)
    pred["Bonus Field"] = ["bonus content"]
    pred["Another Bonus"] = ["more bonus"]
    completion = C("over-extracting", pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    # F1 is macro over GOLD's fields, so extras have no effect on macro F1
    # (but a stricter precision-aware F1 in the full run will penalize them)
    assert r["f1"] > 0.95, f"Extra keys hurt F1 unexpectedly: {r['f1']}"
    print(f"  ✓ extra keys (smoke test allows): f1={r['f1']:.3f}")


def test_both_empty_match():
    """Predicting [] for a field where gold is [] should get full credit."""
    pred = {k: GOLD[k] for k in GOLD}
    pred["Termination For Convenience"] = []   # gold is also []
    completion = C("matching empties", pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    assert r["f1"] > 0.95, f"Empty-matches-empty failed: {r['f1']}"
    print(f"  ✓ empty matches empty: f1={r['f1']:.3f}")


def test_predicting_nonempty_when_gold_empty_hurts():
    """Hallucinating content for a field gold says is empty should hurt F1."""
    pred = dict(GOLD)
    pred["Termination For Convenience"] = ["Either party may terminate at will"]
    completion = C("hallucinating", pred)
    r = composite_reward_single(completion, GOLD, SCHEMA, return_components=True)
    # One field is wrong out of 10 → macro F1 drops from 1.0 to ~0.9
    assert 0.85 < r["f1"] < 0.95, f"F1 didn't reflect hallucination: {r['f1']}"
    print(f"  ✓ hallucinating empty: f1={r['f1']:.3f}")


# ─── Test runner (when invoked directly) ────────────────────────────

def run_all():
    tests = [
        ("A1: perfect match", test_perfect_match_scores_one),
        ("A2: paraphrased value", test_paraphrased_value_scores_partially),
        ("B1: empty schema", test_empty_schema_gets_partial_credit_only),
        ("B2: wrong values", test_wrong_values_score_low),
        ("B3: no tags", test_no_tags_scores_zero),
        ("B4: invalid JSON", test_invalid_json_scores_low),
        ("B5: missing keys", test_missing_keys_scores_low_required),
        ("C1: extra keys", test_extra_keys_dont_help),
        ("C2: both empty match", test_both_empty_match),
        ("C3: hallucinating empty", test_predicting_nonempty_when_gold_empty_hurts),
    ]
    
    print("=" * 70)
    print("VERIFIER SENTINEL SUITE")
    print("=" * 70)
    
    passed = 0
    failed = 0
    for name, test in tests:
        try:
            print(f"\n[{name}]")
            test()
            passed += 1
        except AssertionError as e:
            print(f"  ✗ FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ ERROR: {type(e).__name__}: {e}")
            failed += 1
    
    print()
    print("=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed (out of {len(tests)})")
    print("=" * 70)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all()
    sys.exit(0 if success else 1)
