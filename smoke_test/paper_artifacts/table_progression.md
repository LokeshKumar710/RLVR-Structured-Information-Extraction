| Stage                            | Eval samples    | JSON valid   | Mean reward   | Notes                                 |
|:---------------------------------|:----------------|:-------------|:--------------|:--------------------------------------|
| Qwen2.5-3B (zero-shot)           | 1 toy contract  | Yes          | —             | Manual prompt, no held-out validation |
| + SFT (5 traces, 30 epochs)      | 3 held-out CUAD | 2/3          | 0.298         | 1 of 3 had malformed JSON             |
| + GRPO (20 steps, 4 gens/prompt) | 3 held-out CUAD | 3/3          | 0.529         | +0.230 over SFT (+77%)                |