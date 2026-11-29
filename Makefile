TECTONIC ?= tectonic
.PHONY: paper paper-offline verify results environment
paper:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --keep-logs --outdir build main.tex
paper-offline:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --only-cached --keep-logs --outdir build main.tex
verify:
	python verify_materials.py
results:
	python scripts/summarize_results.py
environment:
	python scripts/check_environment.py
