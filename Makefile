PYTHON ?= python
SEED ?= 42
NUM_SUITES ?= 15
OUTPUT_DIR ?= output
RUNS_DIR ?= runs
TIER ?= standard
TRACING_DIR ?= output-tracing

.PHONY: reproduce reproduce-hard reproduce-tracing check-determinism test clean

reproduce:
	$(PYTHON) cli.py generate --tier $(TIER) --seed $(SEED) --num-suites $(NUM_SUITES) --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py verify --ocr --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py mutate-test --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py eval --output-dir "$(OUTPUT_DIR)" --runs-dir "$(RUNS_DIR)" --from-cache
	$(MAKE) check-determinism
	$(PYTHON) cli.py report --output-dir "$(OUTPUT_DIR)" $(if $(filter standard,$(TIER)),--tracing-dir "$(TRACING_DIR)")

reproduce-hard:
	$(MAKE) reproduce TIER=hard NUM_SUITES=5 OUTPUT_DIR=output-hard

reproduce-tracing:
	$(PYTHON) cli.py challenge generate-tracing --output-dir "$(TRACING_DIR)"
	$(PYTHON) cli.py challenge eval --output-dir "$(TRACING_DIR)" --model gemini-3.8-flash
	$(PYTHON) cli.py challenge eval --output-dir "$(TRACING_DIR)" --model gpt-6.2-sol

check-determinism:
	$(PYTHON) cli.py check-determinism --output-dir "$(OUTPUT_DIR)"

test:
	$(PYTHON) -m pytest -v -s tests/test_mutations.py

clean:
	rm -rf output runs/demo_baseline .pytest_cache
