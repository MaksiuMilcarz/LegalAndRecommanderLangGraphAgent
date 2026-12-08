PY := .venv/bin/python

.PHONY: eda build build-rag build-kg test smoke eval eval-live eval-live-think eval-live-fast viz cli cli-think health

eda:
	$(PY) src/eda/inspect_data.py

build:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --build

build-rag:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --build --rag-only --force

build-kg:
	$(PY) main.py --build --kg-only --force

viz:
	$(PY) main.py --visualize

test:
	$(PY) -m unittest discover -s tests -v

smoke:
	$(PY) -m src.eval.run_eval --smoke --offline

eval:
	$(PY) -m src.eval.run_eval --offline --compare-legacy --concurrent

# Live oMLX eval: runs 3 concurrent workers feeding oMLX continuous batching (~60-90s total!)
eval-live:
	$(PY) -m src.eval.run_eval --live --workers 3 --reasoning auto --compare-legacy --concurrent

eval-live-fast:
	$(PY) -m src.eval.run_eval --live --workers 3 --reasoning off --compare-legacy --concurrent

eval-live-think:
	$(PY) -m src.eval.run_eval --live --workers 3 --reasoning always --compare-legacy --concurrent

cli:
	$(PY) main.py --cli --trace

cli-think:
	$(PY) main.py --cli --trace --reasoning always

health:
	$(PY) main.py --health
