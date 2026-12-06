# PathProof — Deterministic Spatial-Constraint Visual Task Factory

A reproducible, zero-annotation visual benchmark factory for **wheelchair clinic accessibility reasoning**. Generates grid-based clinic floorplans with critical-edge counterfactual variants, renders deterministic PNGs in two lightness-separated visual styles (`wayfinding` and `cad`) with upright visible IDs, verifies rendered pixels against ground truth via pixel read-back and Tesseract OCR, proves verifier soundness via mutation testing (100% catch rate), grades VLMs with a 3-level anti-shortcut grader, and generates a zero-CDN static HTML diagnostic report.

## Repository Layout

```text
pathproof/
├── Dockerfile
├── Makefile
├── requirements.txt
├── README.md
├── cli.py
├── runs/
│   ├── gemini-3.8-flash/       # Recorded live replies
│   ├── gpt-6.2-sol/           # Recorded live replies
│   └── demo_baseline/         # Synthetic fixture
├── src/
│   ├── __init__.py
│   ├── schema.py
│   ├── generator.py
│   ├── renderer.py
│   ├── legibility_gate.py
│   ├── pixel_verify.py
│   ├── grader.py
│   ├── adapters.py
│   ├── eval_runner.py
│   ├── metrics.py
│   ├── manifest.py
│   └── report_gen.py
└── tests/
    ├── test_cache_and_grading.py
    └── test_mutations.py
```

## Quickstart (Offline, Zero API Keys Required)

```bash
make reproduce
```

Or invoke the CLI commands directly:

```bash
python cli.py generate --seed 42 --num-suites 15 --output-dir output
python cli.py verify --ocr --output-dir output
python cli.py mutate-test --output-dir output
python cli.py eval --output-dir output --runs-dir runs --from-cache
python cli.py check-determinism --output-dir output
python cli.py report --output-dir output
```

Cached replies match the SHA-256 of the image dimensions and decoded RGB
pixels, so PNG compression changes preserve cache hits. Records without a
pixel digest fall back to the original PNG file SHA-256. The offline pipeline
checks regenerated file bytes and decoded pixels independently.

## Metrics

Rates include a numerator, denominator, and value. A zero denominator yields
an undefined value. Strict walk validity checks the ID-only route against
passable graph edges. Lenient walk validity permits one skipped junction.
Route format violations count parsed responses with extra non-ID tokens.
Strict route accuracy requires both a valid walk and compliant format.

Barrier type accuracy checks the obstacle types. Full barrier accuracy also
requires their locations. Missing locations on correctly typed barriers have
their own task count. Verdict flip and invariance compare the predicted change
with the expected change among suites with both verdicts parsed. Conditional
variant pass rates use strictly passed baselines as their denominator.

The bundled real-model runs contain one reply per task. Gauge R&R requires
repeated replies or alternate phrasings and is unmeasured for those models.

## Live Model Evaluation

For a 15-suite comparison, generate one dataset and use the same seed and
output directory for both providers. Set the API keys via your shell or Cloud
environment secret settings. The smoke test covers the first five tasks.

```bash
python cli.py generate --seed 42 --num-suites 15 --output-dir output
python cli.py eval --live --adapter openai --model gpt-6.2-sol --limit 5
python cli.py eval --live --adapter gemini --model gemini-3.8-flash --limit 5
python cli.py eval --live --adapter openai --model gpt-6.2-sol
python cli.py eval --live --adapter gemini --model gemini-3.8-flash --workers 5
make reproduce NUM_SUITES=15
```

The full runs reuse matching smoke-test responses from `runs/<model>/`.
Lower `--workers` if the provider limits concurrent requests.
The final scorecard drops the synthetic demo once a real model has responses
for the full generated dataset.

OpenAI-compatible endpoint (OpenAI / OpenRouter / vLLM):

```bash
export OPENAI_API_KEY="..."
python cli.py eval --live --adapter openai --model gpt-4o-mini --gauge-rr
```

Native Google Gemini SDK:

```bash
export GEMINI_API_KEY="..."
python cli.py eval --live --adapter gemini --model gemini-2.5-flash --gauge-rr
```

## Docker

```bash
docker build -t pathproof .
docker run --rm --network none pathproof
```

The container regrades the bundled tracing caches, then regenerates the 15-suite main report with the embedded serpentine scorecard and map.
If your build network uses a private CA, pass its trusted CA bundle with
`docker build --secret id=pip_ca,src=/path/to/ca-bundle.pem -t pathproof .`.

## Hard tier

The Hard tier uses a 17 × 17 grid, two dead-end decoy wings attached to
different junctions, and a minimum of eight junction-to-junction hops to
each reachable exit. It retains the five linked variant types and the same
prompts and grading as Standard. Task IDs start with `hard_`, so both tiers
can share the model cache directories.

```bash
make reproduce-hard
```

This regenerates five Hard suites in `output-hard/`, verifies their pixels and
OCR labels, grades the bundled responses offline, checks determinism, and
writes the Hard report. See `output-hard/comparison.md` for the measured
comparison against the 15-suite Standard dataset.

## Constraint challenges

Five maps each cover split floors, numeric clearance, and reception check-in.
These challenges use exact adjacent tile IDs rather than the junction-only
route convention of Standard and Hard. They measure verdicts, valid walks
and route formatting with no barrier-attribution score.

```bash
python cli.py challenge generate
python cli.py challenge eval --model gpt-6.2-sol
python cli.py challenge eval --model gemini-3.8-flash
```

The generator OCR-reads the rendered IDs and numeric tags, samples cell
fills, and reconstructs the graph from the PNG before saving references.
Split floors join only matching working elevator ends at the same grid
coordinate. Clearance maps use 85 cm minimum doors and a 1:12 maximum ramp
slope. Reception maps include two loops and require visiting R1 before an exit.

The second and third commands regrade the bundled caches without credentials.
Add `--live --adapter openai` or `--live --adapter gemini` for live evaluation.
See [challenge results](output-challenges/comparison.md).

### Advanced constraint challenges

This separate set contains five deterministic tasks per mechanic:

- **Temporal:** a single image shows three labeled frames. Each step can move
  along a corridor open in the arrival frame or wait in place.
- **Weighted:** choose the shortest accessible path with at least 85 cm of
  clearance on every edge and a total distance of at most 28 m.
- **Overpass:** the skybridge overlaps the hallway visually, with edges
  connecting only at labeled nodes.
- **Kiosk:** a synthetic perspective transform, glare, and blur simulate a
  photographed map. A yellow notice overrides the printed elevator status.

The temporal verifier checks rendered door colors and builds a time-expanded
graph. Weighted references use OCR-read distance and clearance labels. The
overpass uses explicit endpoints and a pixel check at the overlap, while the
kiosk verifier reads the notice after rectifying the rendered image.

```bash
python cli.py challenge generate-advanced
python cli.py challenge eval --output-dir output-advanced --model gpt-6.2-sol
python cli.py challenge eval --output-dir output-advanced --model gemini-3.8-flash
```

See [advanced challenge results](output-advanced/comparison.md).

### Unlabeled tracing challenges

15 serpentine maps use 12 hairpins, five tightly packed corridors, and
colored dots as the only intermediate markers. A four-neighbor raster walk
checks that S reaches exactly one labeled exit and recovers the dot order.

Five wayfinding maps use seven colored strands, 18 crossings, a 300 px bundle
with 4 px center spacing, and two or three barriers. The raster verifier
samples each strand, checks that its endpoint is unique, and reads the barrier
marker. It permits pixel occlusion only in the designated crossing and barrier
windows. The grader counts exits and barrier states per line as well as
all-correct maps.

```bash
python cli.py challenge generate-tracing
python cli.py challenge eval --output-dir output-tracing --model gpt-6.2-sol
python cli.py challenge eval --output-dir output-tracing --model gemini-3.8-flash
```

See [tracing results](output-tracing/comparison.md).
