TECTONIC ?= tectonic
.PHONY: paper paper-offline verify
paper:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --keep-logs --outdir build main.tex
paper-offline:
	mkdir -p paper/build
	cd paper && $(TECTONIC) --only-cached --keep-logs --outdir build main.tex
verify:
	python verify_materials.py
