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
docker run --rm pathproof
```
