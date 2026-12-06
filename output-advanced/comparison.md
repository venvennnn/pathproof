# Advanced challenge results

Five fixed cases per mechanic were evaluated live per model. Strict pass requires the correct verdict, an admissible route (optimal on weighted tasks), and compliant node-ID format.

| Mechanic | Gemini 3.8 Flash strict passes | GPT‑6.2 Sol strict passes |
|---|---:|---:|
| [Arrival-frame schedule](images/temporal_00.png) | 5/5 | 5/5 |
| [Shortest path with clearance and battery limits](images/weighted_00.png) | 5/5 | 5/5 |
| [Non-connecting corridor crossing](images/overpass_00.png) | 5/5 | 5/5 |
| [Photographed-style map with a posted override](images/kiosk_01.png) | 5/5 | 5/5 |

Both models passed all 20 cases. This pilot does not show a performance drop or separate the two models. The temporal task uses three labeled frames in one image; the kiosk simulates photographic distortion.

[Task specifications](tasks.json) · [Gemini grades](results/gemini-3.8-flash.json) · [GPT grades](results/gpt-6.2-sol.json)
