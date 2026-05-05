"""
verifier/parser.py — extracts <think> and <answer> from model completions.

The completion format expected:
    <think>...reasoning...</think>
    <answer>...JSON...</answer>

Returns a dataclass with parse status flags so the reward function can
make graded decisions (full credit, partial credit, or zero).
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

# Regex to extract <think> and <answer> blocks — tolerates optional whitespace
TAG_RE = re.compile(
    r"<think>\s*(?P<think>.*?)\s*</think>\s*<answer>\s*(?P<answer>.*?)\s*</answer>",
    re.DOTALL,
)

# Strip ```json``` fences if model adds them despite instructions
FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


@dataclass
class ParsedOutput:
    """Result of parsing a completion. All fields populated even on failure."""
    raw_completion: str
    has_tags: bool = False
    has_think: bool = False
    has_answer: bool = False
    json_parses: bool = False
    schema_valid: bool = False
    required_present: bool = False
    
    think_text: str = ""
    answer_text: str = ""
    obj: Optional[Any] = None
    
    parse_error: str = ""


def parse_output(completion: str, schema: Optional[dict] = None) -> ParsedOutput:
    """
    Parse a model completion. Returns a ParsedOutput with status flags.
    
    Args:
        completion: the raw model output string
        schema: optional JSON schema dict; if provided, validates against it
    
    Returns:
        ParsedOutput with flags indicating which validation tiers passed
    """
    result = ParsedOutput(raw_completion=completion)
    
    # Tier 1: tag presence
    match = TAG_RE.search(completion)
    if not match:
        # Check if at least one tag is present (informative for debugging)
        result.has_think = "<think>" in completion and "</think>" in completion
        result.has_answer = "<answer>" in completion and "</answer>" in completion
        result.parse_error = "missing or malformed tags"
        return result
    
    result.has_tags = True
    result.has_think = True
    result.has_answer = True
    result.think_text = match.group("think").strip()
    result.answer_text = match.group("answer").strip()
    
    # Strip code fences if present
    fence_match = FENCE_RE.match(result.answer_text)
    answer_str = fence_match.group(1) if fence_match else result.answer_text
    
    # Tier 2: JSON parsing
    try:
        result.obj = json.loads(answer_str)
        result.json_parses = True
    except json.JSONDecodeError as e:
        result.parse_error = f"json parse failed: {e}"
        return result
    
    # Tier 3: schema validation (if schema provided)
    if schema is not None:
        if not isinstance(result.obj, dict):
            result.parse_error = "answer is not a JSON object"
            return result
        
        # Check that all required schema properties are present as keys
        # (we don't enforce types deeply — that's a heavier check we can add)
        required = schema.get("required", list(schema.get("properties", {}).keys()))
        keys_present = set(result.obj.keys())
        missing = set(required) - keys_present
        
        if not missing:
            result.required_present = True
            result.schema_valid = True   # for our task, required-present == schema-valid
    else:
        # No schema given: count parsing as full validation
        result.schema_valid = True
        result.required_present = True
    
    return result
