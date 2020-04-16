# Handwritten Digit Recognizer (MNIST)

A beginner-friendly CNN that classifies 28×28 grayscale digits (0–9).

## Setup
```bash
cd projects/03-mnist-digit-recognizer
pip install -r requirements.txt
PYTHONPATH=src python scripts/train_mnist.py
```

## Architecture
Conv(1→32) → Pool → Conv(32→64) → Pool → FC(128) → FC(10)
