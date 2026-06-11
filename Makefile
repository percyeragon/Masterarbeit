# =====================================================
# Masterarbeit: Retrieval Experiments Pipeline
# =====================================================

PYTHON := .env/bin/python

DATA_DIR := data/processed

# Transform scripts
TRANSFORM_NATURAL := src.transform_data.transform_data_jobs_natural_queries
TRANSFORM_KEYWORD := src.transform_data.transform_data_jobs_keyword_queries
TRANSFORM_MIXED := src.transform_data.transform_data_jobs_mixed_queries

# Evaluation script
RUN_SCRIPT := src.evaluation.run_experiments

# Default dataset sizes
SIZE ?= full

# =====================================================
# HELP
# =====================================================

.PHONY: help setup transform-natural transform-keyword natural keyword clean

help:
	@echo "Targets:"
	@echo "  make setup"
	@echo "  make transform-natural SIZE=1000"
	@echo "  make transform-keyword SIZE=1000"
	@echo "  make natural SIZE=1000"
	@echo "  make keyword SIZE=1000"
	@echo "  make clean"

# =====================================================
# SETUP
# =====================================================

setup:
	python3 -m venv .env
	.env/bin/pip install -r requirements.txt

# =====================================================
# DATA TRANSFORMATION
# =====================================================

DATA_RAW := data/raw/data_jobs.csv
DATA_DIR := data/processed

transform-natural:
	$(PYTHON) -m $(TRANSFORM_NATURAL) \
		--input $(DATA_RAW) \
		--output $(DATA_DIR)/jobs_beir_natural \
		--size $(SIZE)

transform-keyword:
	$(PYTHON) -m $(TRANSFORM_KEYWORD) \
		--input $(DATA_RAW) \
		--output $(DATA_DIR)/jobs_beir_keyword \
		--size $(SIZE)

transform-mixed:
	$(PYTHON) -m $(TRANSFORM_MIXED) \
		--input $(DATA_RAW) \
		--output $(DATA_DIR)/jobs_beir_mixed \
		--size $(SIZE)
# =====================================================
# EXPERIMENTS
# =====================================================

natural:
ifndef SIZE
	$(error SIZE nicht gesetzt (z.B. SIZE=1000))
endif
	$(PYTHON) -m $(RUN_SCRIPT) \
		--dataset $(DATA_DIR)/jobs_beir_natural \
		--tag natural_$(SIZE)

keyword:
ifndef SIZE
	$(error SIZE nicht gesetzt (z.B. SIZE=1000))
endif
	$(PYTHON) -m $(RUN_SCRIPT) \
		--dataset $(DATA_DIR)/jobs_beir_keyword \
		--tag keyword_$(SIZE)

mixed:
ifndef SIZE
	$(error SIZE nicht gesetzt (z.B. SIZE=1000))
endif
	$(PYTHON) -m $(RUN_SCRIPT) \
		--dataset $(DATA_DIR)/jobs_beir_mixed \
		--tag mixed_$(SIZE)
# =====================================================
# CLEAN
# =====================================================

clean:
	rm -rf src/evaluation/results
	rm -rf results