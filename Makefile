PYTHON ?= python
DATA_DIR ?= data/interim
INPUT_DIR ?= data/raw
REPORT_DIR ?= artifacts/day-04

.PHONY: reproduce reproduce-day03 reproduce-day02
# Train on Train and evaluate only on Calibration.
reproduce:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day04 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day03: REPORT_DIR = artifacts/day-03
reproduce-day03:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day03 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day02: REPORT_DIR = artifacts/day-02
reproduce-day02:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day02 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"
