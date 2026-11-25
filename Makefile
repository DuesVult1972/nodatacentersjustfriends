PY ?= ./.venv/bin/python
export PYTHONPATH := .

.PHONY: setup model test sim clean

setup:
	python3.13 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch transformers safetensors numpy

model:
	./venv-fetch-model.sh

test:
	$(PY) -m unittest discover -s tests -t .

sim:
	$(PY) scripts/simfleet.py

clean:
	rm -rf mesh/__pycache__ tests/__pycache__ scripts/__pycache__
