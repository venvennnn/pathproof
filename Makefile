PYTHON ?= python
SEED ?= 42
NUM_SUITES ?= 15
OUTPUT_DIR ?= output
RUNS_DIR ?= runs
TIER ?= standard

.PHONY: reproduce reproduce-hard check-determinism test clean

reproduce:
	$(PYTHON) cli.py generate --tier $(TIER) --seed $(SEED) --num-suites $(NUM_SUITES) --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py verify --ocr --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py mutate-test --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py eval --output-dir "$(OUTPUT_DIR)" --runs-dir "$(RUNS_DIR)" --from-cache
	$(MAKE) check-determinism
	$(PYTHON) cli.py report --output-dir "$(OUTPUT_DIR)"

reproduce-hard:
	$(MAKE) reproduce TIER=hard NUM_SUITES=5 OUTPUT_DIR=output-hard

check-determinism:
	$(PYTHON) cli.py check-determinism --output-dir "$(OUTPUT_DIR)"

test:
	$(PYTHON) -m pytest -v -s tests/test_mutations.py

clean:
	rm -rf output runs/demo_baseline .pytest_cache
