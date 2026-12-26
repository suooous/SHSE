TECTONIC ?= tectonic
.PHONY: paper paper-offline verify results test preview
paper:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --keep-logs --outdir build main.tex
paper-offline:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --only-cached --keep-logs --outdir build main.tex
verify:
	python verify_materials.py
results:
	python -m shse results
test:
	python -m pytest -q
preview:
	python -m http.server 8000 --directory website
