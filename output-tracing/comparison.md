# Visual tracing results

The serpentine set expands the original five maps with ten fixed additional seeds. The original prompts, images, and responses were reused. The wayfinding set remains at five maps.

| Model | Serpentine exits | Exact dot sequences | Serpentine strict passes | Wayfinding line exits | Wayfinding barrier states | Wayfinding strict passes |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.8-flash` | 4/15 (26.7%) | 0/15 (0.0%) | 0/15 (0.0%) | 35/35 (100.0%) | 35/35 (100.0%) | 5/5 (100.0%) |
| `gpt-6.2-sol` | 13/15 (86.7%) | 13/15 (86.7%) | 13/15 (86.7%) | 35/35 (100.0%) | 35/35 (100.0%) | 5/5 (100.0%) |

On [`serpentine_00`](images/serpentine_00.png), Gemini predicted **E2** with **red → orange → red → red → teal**. The raster-verified answer is **E2** with **blue → orange → purple → red → teal**.

[Main report](../output/report.html#serpentine) · [Task specifications](tasks.json) · [Gemini grades](results/gemini-3.8-flash.json) · [GPT grades](results/gpt-6.2-sol.json)
