# Standard and Hard results

Both tiers used the same live models, prompts, and grader. Hard uses 17 × 17 maps with two dead-end decoys per suite.

- Standard reachable routes spanned 3–7 hops (mean 4.3).
- Hard reachable routes spanned 8–12 hops (mean 8.7).

| Model | Tier | Verdict | Strict walk | Format violations | Full barrier attribution | Strict suite passes |
|---|---|---:|---:|---:|---:|---:|
| `gemini-3.8-flash` | Standard | 75/75 (100%) | 75/75 (100%) | 2/75 (3%) | 66/75 (88%) | 6/15 (40%) |
| `gemini-3.8-flash` | Hard | 25/25 (100%) | 25/25 (100%) | 0/25 (0%) | 25/25 (100%) | 5/5 (100%) |
| `gpt-6.2-sol` | Standard | 75/75 (100%) | 75/75 (100%) | 45/75 (60%) | 74/75 (99%) | 3/15 (20%) |
| `gpt-6.2-sol` | Hard | 25/25 (100%) | 25/25 (100%) | 9/25 (36%) | 25/25 (100%) | 1/5 (20%) |

Both models scored 100% on strict walk validity at both tiers. The five Hard suites show a difference in format compliance and strict suite passes. This sample provides no evidence of a walk-validity drop.

[Hard report](report.html) · [Hard metrics](metrics.json) · [Standard metrics](../output/metrics.json)
