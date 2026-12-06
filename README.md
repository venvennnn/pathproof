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
│   └── demo_baseline/          # Pre-populated offline cached run (with Gauge R&R)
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
    └── test_mutations.py
```

## Quickstart (Offline, Zero API Keys Required)

```bash
make reproduce
make check-determinism
```

Or invoke the CLI commands directly:

```bash
python cli.py generate --seed 42 --num-suites 6 --output-dir output
python cli.py verify --output-dir output
python cli.py mutate-test --output-dir output
python cli.py eval --output-dir output --runs-dir runs --from-cache
python cli.py report --output-dir output
python cli.py check-determinism --output-dir output
```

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

The container reproduces the 15-suite report from the bundled response caches.
If your build network uses a private CA, pass its trusted CA bundle with
`docker build --secret id=pip_ca,src=/path/to/ca-bundle.pem -t pathproof .`.
