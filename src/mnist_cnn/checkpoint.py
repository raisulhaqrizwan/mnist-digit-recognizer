"""Save and load model checkpoints."""
from pathlib import Path
import torch
from .model import DigitCNN

def save_checkpoint(model: DigitCNN, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

def load_checkpoint(path: str, device: str = "cpu") -> DigitCNN:
    model = DigitCNN()
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model
