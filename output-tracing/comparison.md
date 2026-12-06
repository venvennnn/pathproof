# Visual tracing results

Five pre-generated maps per mechanic were evaluated live with each model. The offline replay matched both live scorecards byte for byte.

| Model | Serpentine exits | Exact dot sequences | Serpentine strict passes | Wayfinding line exits | Wayfinding barrier states | Wayfinding strict passes |
|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.8-flash` | 3/5 | 0/5 | 0/5 | 35/35 | 35/35 | 5/5 |
| `gpt-6.2-sol` | 5/5 | 5/5 | 5/5 | 35/35 | 35/35 | 5/5 |

The serpentine pilot separated the models on exact checkpoint order. Both models completed all seven color-to-exit and barrier mappings on every wayfinding map. Five maps per mechanic make this a pilot estimate.

On [`serpentine_00`](images/serpentine_00.png), Gemini correctly named **E2**. Its checkpoint sequence was **red → orange → red → red → teal**. The raster-verified order was **blue → orange → purple → red → teal**.

[Wayfinding example](images/wayfinding_00.png) · [Task specifications](tasks.json) · [Gemini grades](results/gemini-3.8-flash.json) · [GPT grades](results/gpt-6.2-sol.json)
