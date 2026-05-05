"""
Shared prompts module — single source of truth for system and user prompts.

CRITICAL: SFT, GRPO, and inference must all use IDENTICAL prompts.
A 3B model trained on prompt A will not reliably emit the trained format
when given prompt B. Mismatch → format collapse.

If you need to update a prompt, update it here. Every consumer imports from this module.
"""
import json

SYSTEM_PROMPT = (
    "You are an expert at extracting structured information from legal contracts.\n\n"
    "Given a contract and a JSON schema, extract the relevant clauses for each field. "
    "Output your reasoning inside <think>...</think> tags, then output the filled JSON "
    "inside <answer>...</answer> tags.\n\n"
    "For fields where no relevant clause exists in the contract, output an empty list []."
)


def build_user_prompt(source_text: str, gold_keys: list, max_chars: int = 8000) -> str:
    """
    Build the user-facing prompt portion. The schema is described as a flat
    list of fields, each expected to be a list of strings.
    """
    schema_str = json.dumps(
        {k: "list of strings" for k in gold_keys},
        indent=2,
    )
    return (
        f"Contract:\n\"\"\"\n{source_text[:max_chars]}\n\"\"\"\n\n"
        f"Schema (extract these fields):\n{schema_str}\n\n"
        f"Provide your reasoning and the filled JSON."
    )


def build_messages(source_text: str, gold_keys: list, completion: str = None) -> list:
    """
    Build the full message list. If completion is None, returns the prompt
    portion only (for inference). If provided, includes the assistant turn (for SFT).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(source_text, gold_keys)},
    ]
    if completion is not None:
        messages.append({"role": "assistant", "content": completion.strip()})
    return messages
