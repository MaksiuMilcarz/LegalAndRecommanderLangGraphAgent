PY := .venv/bin/python

.PHONY: setup setup-hf package package-zip eda build build-rag build-kg test smoke eval eval-live eval-adversarial-live eval-mega eval-mega-live eval-live-think eval-live-fast eval-live-fast-route viz cli cli-think cli-fast cli-mlx cli-hf speakeasy health

setup:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --setup

setup-hf:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --setup --download-hf

# Clean, test-free OLAT submission bundle matching old/README.md
package:
	$(PY) scripts/package_submission.py

package-zip:
	$(PY) scripts/package_submission.py --zip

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

# Live oMLX eval: runs 3 concurrent workers feeding oMLX continuous batching
eval-live:
	$(PY) -m src.eval.run_eval --live --workers 3 --routing semantic --reasoning auto --compare-legacy --concurrent

eval-adversarial-live:
	$(PY) -m tests.test_adversarial --live

# Huge unified benchmark (270+ cases: 120+ NEW + all existing + adversarial) + presentation charts!
eval-mega:
	MPLCONFIGDIR=/tmp/mpl $(PY) -m src.eval.mega_suite --offline

eval-mega-live:
	MPLCONFIGDIR=/tmp/mpl $(PY) -m src.eval.mega_suite --live --workers 3 --routing semantic --reasoning auto

eval-live-fast-route:
	$(PY) -m src.eval.run_eval --live --workers 3 --routing fast --reasoning auto --compare-legacy --concurrent

eval-live-fast:
	$(PY) -m src.eval.run_eval --live --workers 3 --routing fast --reasoning off --compare-legacy --concurrent

eval-live-think:
	$(PY) -m src.eval.run_eval --live --workers 3 --routing semantic --reasoning always --compare-legacy --concurrent

cli:
	$(PY) main.py --cli --trace --routing semantic

cli-fast:
	$(PY) main.py --cli --trace --routing fast

cli-think:
	$(PY) main.py --cli --trace --routing semantic --reasoning always

cli-mlx:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --cli --trace --backend mlx

cli-hf:
	HF_HUB_DISABLE_XET=1 $(PY) main.py --cli --trace --backend transformers

speakeasy:
	$(PY) main.py --speakeasy

health:
	$(PY) main.py --health
