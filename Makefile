PY ?= ./.venv/bin/python
export PYTHONPATH := .

.PHONY: setup model swift demo verify failover test clean

install:
	$(PY) install/install.py

web:
	$(PY) -m mesh.cli web --nodes nodes.json

web-lan:
	$(PY) -m mesh.cli web --nodes nodes.json --host 0.0.0.0

link:
	$(PY) -m mesh.cli link --airdrop

host:
	$(PY) -m mesh.cli host --model models/Qwen3-0.6B --layers 0:4 --tls --check

link-worker:
	$(PY) -m mesh.cli link --worker --airdrop

ios-check:
	./scripts/ios-preflight.sh

ios:
	cd swift && ./build-and-install-ios.command

setup:
	python3.13 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install torch transformers safetensors numpy

model:
	./venv-fetch-model.sh

swift:
	./swift/build-macos.sh

demo:
	$(PY) -m mesh.cli demo --max-tokens 32

verify:
	$(PY) -m mesh.cli verify --max-tokens 8

native:
	$(PY) -m mesh.cli demo --native iphone --max-tokens 32

failover:
	$(PY) -m mesh.cli failover --kill-after 4 --max-tokens 16

bench:
	$(PY) scripts/bench_single.py cpu mps

latency:
	$(PY) scripts/latency_matrix.py

NODES ?= nodes.json

doctor:
	$(PY) -m mesh.cli doctor --nodes $(NODES)

chat:
	$(PY) -m mesh.cli chat --nodes $(NODES)

spec:
	$(PY) -m mesh.cli demo --draft-layers 24 --speculate-k 4 --max-tokens 24

test:
	$(PY) -m unittest discover -s tests -t . -v

clean:
	rm -rf swift/build .venv/__pycache__ mesh/__pycache__ tests/__pycache__
