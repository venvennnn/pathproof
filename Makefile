PYTHON ?= python

.PHONY: reproduce check-determinism test clean

reproduce:
	$(PYTHON) cli.py generate --seed 42 --num-suites 6 --output-dir output
	$(PYTHON) cli.py verify --output-dir output
	$(PYTHON) cli.py mutate-test --output-dir output
	$(PYTHON) cli.py eval --output-dir output --runs-dir runs --from-cache
	$(PYTHON) cli.py report --output-dir output

check-determinism:
	$(PYTHON) cli.py check-determinism --output-dir output

test:
	$(PYTHON) -m pytest -v -s tests/test_mutations.py

clean:
	rm -rf output runs/demo_baseline .pytest_cache
