PYTHON ?= python3.12

.PHONY: demo test smoke data features train
demo:
	$(PYTHON) -m fraud_detection.demo.run
test:
	$(PYTHON) -m pytest -q
smoke:
	$(PYTHON) -m scripts.smoke_demo
data:
	$(PYTHON) -m fraud_detection.data.split
features:
	$(PYTHON) -m fraud_detection.features.build_features
train:
	$(PYTHON) -m fraud_detection.models.train
