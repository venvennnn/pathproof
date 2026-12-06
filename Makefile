PYTHON ?= python
SEED ?= 42
NUM_SUITES ?= 15
OUTPUT_DIR ?= output
RUNS_DIR ?= runs

.PHONY: reproduce check-determinism test clean

reproduce:
	$(PYTHON) cli.py generate --seed $(SEED) --num-suites $(NUM_SUITES) --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py verify --ocr --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py mutate-test --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) cli.py eval --output-dir "$(OUTPUT_DIR)" --runs-dir "$(RUNS_DIR)" --from-cache
	$(MAKE) check-determinism
	$(PYTHON) cli.py report --output-dir "$(OUTPUT_DIR)"

check-determinism:
	$(PYTHON) cli.py check-determinism --output-dir "$(OUTPUT_DIR)"

test:
	$(PYTHON) -m pytest -v -s tests/test_mutations.py

clean:
	rm -rf output runs/demo_baseline .pytest_cache
