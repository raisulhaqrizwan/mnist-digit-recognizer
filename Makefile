.PHONY: train test
train:
	PYTHONPATH=src python scripts/train_mnist.py
test:
	PYTHONPATH=src pytest tests/ -q
