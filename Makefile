PYTHON ?= python
DATA_DIR ?= data/interim
INPUT_DIR ?= data/raw
REPORT_DIR ?= artifacts/day-03

.PHONY: reproduce reproduce-day02
# Build the current artifacts without computing any label statistics on Test.
reproduce:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day03 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day02: REPORT_DIR = artifacts/day-02
reproduce-day02:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day02 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"
