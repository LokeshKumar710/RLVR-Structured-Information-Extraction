"""GRPO-Verify reward package."""
from .parser import parse_output, ParsedOutput
from .rewards import schema_reward, field_f1_reward
from .composite import composite_reward, composite_reward_single, WEIGHTS

__all__ = [
    "parse_output",
    "ParsedOutput",
    "schema_reward",
    "field_f1_reward",
    "composite_reward",
    "composite_reward_single",
    "WEIGHTS",
]

# Shared prompts (SFT/GRPO/inference must agree)
from .prompts import SYSTEM_PROMPT, build_user_prompt, build_messages
