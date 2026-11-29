PYTHON ?= python
FIGURE_PYTHON ?= python
.PHONY: all pdf offline tables figures install-tex clean
all: pdf
pdf:
	$(PYTHON) scripts/build.py
offline:
	$(PYTHON) scripts/build.py --offline
tables:
	$(PYTHON) scripts/prepare_tables.py
	$(PYTHON) scripts/prepare_statistics95.py
	$(PYTHON) scripts/prepare_visual_restructure.py
figures:
	$(FIGURE_PYTHON) scripts/draw_visual_restructure.py
	$(FIGURE_PYTHON) scripts/draw_continuation95.py
install-tex:
	$(PYTHON) scripts/install_tex.py
clean:
	$(PYTHON) -c 'import shutil; shutil.rmtree("build", ignore_errors=True)'

# All figures use saved evidence or method schematics; original user images are archived unchanged.
