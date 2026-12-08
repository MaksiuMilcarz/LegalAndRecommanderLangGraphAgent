PY := .venv/bin/python

.PHONY: eda build build-nodense test smoke eval eval-live cli health

eda:
	$(PY) src/eda/inspect_data.py

build:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --build

build-nodense:
	$(PY) main.py --build --no-dense

test:
	$(PY) -m unittest discover -s tests -v

smoke:
	$(PY) -m src.eval.run_eval --smoke --offline

eval:
	$(PY) -m src.eval.run_eval --offline --compare-legacy

eval-live:
	$(PY) -m src.eval.run_eval --live --compare-legacy --concurrent

cli:
	$(PY) main.py --cli --trace

health:
	$(PY) main.py --health
