# Constraint challenge results

Both models were evaluated live on 15 pixel-verified maps, then regraded from cache. Scores report valid walks and strict passes (correct verdict, valid walk, and compliant route format).

| Mechanic | Gemini valid walks | Gemini strict passes | GPT valid walks | GPT strict passes |
|---|---:|---:|---:|---:|
| Split floors | 5/5 | 5/5 | 5/5 | 5/5 |
| Numeric clearance | 5/5 | 5/5 | 5/5 | 5/5 |
| Reception check-in | 5/5 | 5/5 | 5/5 | 5/5 |

This sample did not separate the models. Both completed every task under strict scoring. The challenge uses exact cell-by-cell walks and does not score barrier attribution, so its rates use a different protocol from Standard and Hard.

[Split-floor map](images/floors_03.png) · [Numeric map](images/clearance_03.png) · [Reception map](images/reception_00.png)
