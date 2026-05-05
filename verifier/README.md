# Verifier Package (Smoke-Test Version)

Two-component composite reward for GRPO training.

## Components

| Component | Weight | Purpose |
|---|---|---|
| `schema_reward` | 0.20 | Graded ladder: tags → parses → schema-valid → required-present |
| `field_f1_reward` | 0.80 | Macro-F1 across fields with token-level partial credit |

## Reward formula

R_total = 0.20 * R_schema + 0.80 * R_F1

## Usage

    from verifier import composite_reward, composite_reward_single
    
    # Single completion (debugging)
    r = composite_reward_single(completion, gold, schema, return_components=True)
    
    # Batch (TRL-compatible)
    rewards = composite_reward(
        completions=["<think>...</think><answer>{...}</answer>", ...],
        gold=[{...}, ...],
        schema=[{...}, ...],
    )

## Full-run additions (planned)

The full run will add:
- Hallucination penalty (source-grounded ROUGE-L)
- Anti-empty gate (multiplicative)
- Anti-skeleton gate
- Format gating (multiplicative on F1, not additive)
- Completeness reward
- Coverage reward
- Calibration reward

The smoke test deliberately omits these to validate the wiring at minimal complexity.
