VENV := .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
export PYTHONPATH := $(CURDIR)

.PHONY: setup sync ssh hami smoke smoke-stub test alerts repl harness app-harness dashboards locust crew kernel evict warmup

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -U pip
	$(VENV)/bin/pip install -r requirements.txt
	@echo
	@echo "Laptop:  make test && make smoke-stub"
	@echo "GPU box: see docs/RUNBOOK.md"

sync:
	bash cluster/scripts/sync_to_lambda.sh

ssh:
	bash cluster/scripts/ssh.sh

# The engines first, and then our path. On the GPU box.
smoke:
	$(PYTHON) -m benchmarks.smoke

smoke-stub:
	$(PYTHON) -m benchmarks.smoke --stub --output results/smoke-stub

hami:
	bash cluster/hami/install.sh

test:
	$(PYTHON) -m pytest tests/

alerts:
	bash cluster/monitoring/test_alerts.sh

kernel:
	$(PYTHON) -m control.kernels.engineering --q 128 --kv 2048

evict:
	$(PYTHON) -m control.router.kv_eviction --policy prefix_protect --need 1024

warmup:
	$(PYTHON) -m control.router.warmup --budget 1500 --prefix 256

repl:
	$(PYTHON) -m control.gateway.repl

harness:
	$(PYTHON) -m control.gateway.harness --list

app-harness:
	$(PYTHON) -m app.edge_harness --list

dashboards:
	$(PYTHON) -m control.observability.five

locust:
	$(PYTHON) -m pip install -q -r requirements-load.txt
	$(PYTHON) -m locust -f app/locustfile.py --web-host 127.0.0.1

crew:
	$(PYTHON) -m app.crew_flood --rounds 24 --workers 8
