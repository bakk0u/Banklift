HOST_BIND ?= 127.0.0.1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=1
# Study stages read files produced by earlier stages.
.NOTPARALLEL:

.PHONY: all data train evaluate test demo
all: data train evaluate causal replay scale audit verify test
data:
	python study.py data
train:
	python study.py train
evaluate:
	python study.py evaluate
	python report.py
test:
	python -m pytest -q
demo:
	streamlit run app.py --server.headless true --server.address ${HOST_BIND} --browser.gatherUsageStats false

export POLARS_MAX_THREADS=2
.PHONY: causal replay scale audit api verify
causal:
	sha256sum -c protocol.sha256
	python trial.py
	python policy.py
replay:
	python replay.py
scale:
	python scale.py
audit:
	python audit.py
	python sensitivity.py
	python display.py
api:
	uvicorn service:app --host ${HOST_BIND} --port 8000
verify:
	python verify.py
