PYTHON ?= python
DATA_DIR ?= data/interim
INPUT_DIR ?= data/raw
REPORT_DIR ?= artifacts/day-02

.PHONY: reproduce
# Current stage only. Model fitting and the final Test evaluation are not part of Day 2.
reproduce:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day02 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"
