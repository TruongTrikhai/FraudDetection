PYTHON ?= python
DATA_DIR ?= data/interim
INPUT_DIR ?= data/raw
TRAIN_DEVICE ?= gpu
export FRAUD_TRAIN_DEVICE = $(TRAIN_DEVICE)
REPORT_DIR ?= artifacts/day-13
FROZEN_DIR ?= artifacts/day-13-input
DAY09_DIR ?= artifacts/day-09-gpu
BATCHES ?= 2
BASELINE_DIR ?=

.PHONY: reproduce reproduce-day21 dashboard reproduce-day20 reproduce-day19 reproduce-day18 reproduce-day17 reproduce-day16 reproduce-day15 reproduce-day14 reproduce-day12 reproduce-day11 reproduce-day10 reproduce-day09 reproduce-day08 reproduce-day07 reproduce-day06 reproduce-day05 reproduce-day04 reproduce-day03 reproduce-day02
reproduce-day12 reproduce-day11 reproduce-day10: export PYOPENCL_NO_CACHE = 1
reproduce reproduce-day12 reproduce-day11 reproduce-day10: export MPLBACKEND = Agg
# After publication the default is aggregate replay. The original Kaggle run
# explicitly requested finalization and the runner rejects subsequent attempts.
reproduce:
	"$(PYTHON)" -X utf8 -u -m app.day13 --frozen-dir "$(FROZEN_DIR)" --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)" $(if $(filter 1,$(FINALIZE)),--finalize)

reproduce-day21: REPORT_DIR = artifacts/day-21
reproduce-day21:
	uv run --locked python -X utf8 -u -m src.stream_simulator --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)" $(if $(LIMIT),--limit "$(LIMIT)") $(if $(RATE),--rate "$(RATE)") $(if $(BATCH_SIZE),--batch-size "$(BATCH_SIZE)")

dashboard: REPORT_DIR = artifacts/day-21
dashboard:
	uv run --locked --group dashboard python -m streamlit run app/dashboard.py --server.address=127.0.0.1 --server.headless=true --browser.gatherUsageStats=false -- --report-dir "$(REPORT_DIR)"

reproduce-day20: REPORT_DIR = artifacts/day-20
reproduce-day20:
	uv run --locked python -X utf8 -u -m fraud_detection.day20 --day09-dir "$(DAY09_DIR)" --report-dir "$(REPORT_DIR)" $(if $(AS_OF),--as-of "$(AS_OF)")

reproduce-day19: REPORT_DIR = artifacts/day-19
reproduce-day19:
	uv run --project monitoring --locked python -X utf8 -u src/monitor.py --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day18: REPORT_DIR = artifacts/day-18
reproduce-day18:
	uv run --locked --group benchmark python -X utf8 -u -m app.day18 --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day17: REPORT_DIR = artifacts/day-17
reproduce-day17:
	"$(PYTHON)" -X utf8 -u -m app.day17 --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day16: REPORT_DIR = artifacts/day-16
reproduce-day16:
	"$(PYTHON)" -X utf8 -u -m app.day16 --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day15: REPORT_DIR = artifacts/day-15
reproduce-day15:
	"$(PYTHON)" -X utf8 -u -m app.day15 --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day14: REPORT_DIR = artifacts/day-14
reproduce-day14:
	"$(PYTHON)" -X utf8 -u -m app.day14 --data-dir "$(DATA_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day12: REPORT_DIR = artifacts/day-12
reproduce-day12:
	"$(PYTHON)" -X utf8 -u -m app.day12 --day09-dir "$(DAY09_DIR)" --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day11: REPORT_DIR = artifacts/day-11
reproduce-day11:
	"$(PYTHON)" -X utf8 -u -m app.day11 --day09-dir "$(DAY09_DIR)" --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day10: REPORT_DIR = artifacts/day-10
reproduce-day10:
	"$(PYTHON)" -I -X utf8 -u -m fraud_detection.day10 --day09-dir "$(DAY09_DIR)" --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day09: REPORT_DIR = artifacts/day-09$(if $(filter gpu,$(TRAIN_DEVICE)),-gpu)
reproduce-day09:
	"$(PYTHON)" -I -X utf8 -u -m fraud_detection.day09 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)" --batches "$(BATCHES)"

reproduce-day08: REPORT_DIR = artifacts/day-08
reproduce-day08:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day08 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day07: REPORT_DIR = artifacts/day-07
reproduce-day07:
	"$(PYTHON)" -I -X utf8 src/features_offline.py --behavior --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day06: REPORT_DIR = artifacts/day-06
reproduce-day06:
	"$(PYTHON)" -I -X utf8 src/features_offline.py --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

# Omit BASELINE_DIR to rebuild B0/B1, or supply a verified Day 4 output directory.
reproduce-day05: REPORT_DIR = artifacts/day-05
reproduce-day05:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day05 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)" $(if $(BASELINE_DIR),--baseline-dir "$(BASELINE_DIR)")

# Train on Train and evaluate only on Calibration.
reproduce-day04: REPORT_DIR = artifacts/day-04
reproduce-day04:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day04 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day03: REPORT_DIR = artifacts/day-03
reproduce-day03:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day03 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"

reproduce-day02: REPORT_DIR = artifacts/day-02
reproduce-day02:
	"$(PYTHON)" -I -X utf8 -m fraud_detection.day02 --data-dir "$(DATA_DIR)" --input-dir "$(INPUT_DIR)" --report-dir "$(REPORT_DIR)"
