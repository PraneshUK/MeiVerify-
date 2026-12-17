# DocVerify -- primary entrypoints.
# On Windows without GNU Make: run the python commands shown below,
# or install make via chocolatey / scoop.

.PHONY: env-check data train-detector eval-robustness train-vlm serve test clean install

PYTHON ?= python
export PYTHONPATH := src:$(PYTHONPATH)

install:
	$(PYTHON) -m pip install -e .
	$(PYTHON) -m pip install -r requirements.txt

env-check:
	$(PYTHON) scripts/env_check.py

data:
	$(PYTHON) scripts/prepare_data.py --profile $${DOCVERIFY_PROFILE:-t4}

train-detector:
	$(PYTHON) -m docverify.train.train_detector --config configs/detector/dual_stream.yaml --profile $${DOCVERIFY_PROFILE:-t4}

eval-robustness:
	$(PYTHON) -m docverify.eval.robustness --config configs/robustness/perturbations.yaml --profile $${DOCVERIFY_PROFILE:-t4}
	$(PYTHON) -m docverify.eval.plot_robustness
	$(PYTHON) -m docverify.eval.failure_analysis --experiment dual_stream --profile $${DOCVERIFY_PROFILE:-t4}

train-vlm:
	$(PYTHON) -m docverify.vlm.train_lora --config configs/vlm/lora_r16.yaml

serve:
	$(PYTHON) -m uvicorn docverify.serve.app:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest tests/ -v

clean:
	rm -rf artifacts/checkpoints/* artifacts/logs/* artifacts/figures/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
