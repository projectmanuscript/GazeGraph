.PHONY: help env verify test preprocess features train eval stats ablations stress chbmit figures clean

PYTHON ?= python3
export GAZEGRAPH_ROOT ?= $(CURDIR)

help:
	@echo "GazeGraph reproducible pipeline targets:"
	@echo "  make env         - Create local venv and install dependencies"
	@echo "  make verify      - Run AST syntax, pure-ASCII, and mathematical invariant checks"
	@echo "  make test        - Run pytest suite"
	@echo "  make preprocess  - Stage 01: EEG preprocessing"
	@echo "  make features    - Stage 02: Spectral and wPLI/AEC graph extraction"
	@echo "  make train       - Stage 03: 29-fold LOPO training"
	@echo "  make eval        - Stage 04: R1-R6 calibration and latency"
	@echo "  make stats       - Stage 05: LME, NBS, and bootstrap statistics"
	@echo "  make ablations   - Stage 06: Component ablations and electrode loss"
	@echo "  make stress      - Stage 07: Stress tests and ICLabel/order controls"
	@echo "  make chbmit      - Stage 08: CHB-MIT external clinical validation"
	@echo "  make figures     - Stage 09: Publication figure scripts"
	@echo "  make clean       - Remove local Python bytecode caches"

env:
	$(PYTHON) -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt

verify:
	$(PYTHON) -m unittest discover -s tests -v

test:
	$(PYTHON) -m pytest -v

preprocess:
	$(PYTHON) -u 01_preprocessing/preprocess_eeg.py

features:
	$(PYTHON) -u 02_features/windowing_and_features.py

train:
	$(PYTHON) -u 03_models/loso_trainer.py

eval:
	$(PYTHON) -u 04_evaluation/step7_calibration_gate2.py

stats:
	$(PYTHON) -u 05_statistics/statistics_lme_nbs.py

ablations:
	$(PYTHON) -u 06_ablations/ablations_and_confounds.py

stress:
	$(PYTHON) -u 07_stress_tests/audit_leakage_and_overfitting.py

chbmit:
	$(PYTHON) -u 08_external_validation/chbmit_external_replication.py

figures:
	$(PYTHON) -u 09_figures/interpretability_and_figures.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.py[co]" -delete
