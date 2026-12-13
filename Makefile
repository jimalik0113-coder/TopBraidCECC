.PHONY: test data figures audit paper reproduce-all reproduce-fast

PYTHON ?= python

test:
	$(PYTHON) -m pytest tests

data:
	$(PYTHON) scripts/run_tier1_tier2.py
	$(PYTHON) scripts/run_tier3_fibonacci.py
	$(PYTHON) scripts/run_tier4_ext_arc.py
	$(PYTHON) scripts/run_tier4_microscopic.py
	$(PYTHON) scripts/run_b4_liouville_benchmarks.py
	$(PYTHON) scripts/run_extended_benchmarks.py
	$(PYTHON) scripts/run_core_benchmarks.py
	$(PYTHON) scripts/compute_dense_viz_data.py

figures:
	$(PYTHON) scripts/make_figures.py

audit:
	$(PYTHON) scripts/audit_numbers.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

reproduce-all:
	$(PYTHON) reproduce_all.py

reproduce-fast:
	$(PYTHON) reproduce_all.py --fast
