"""Predict a single MNIST-like tensor or image path."""
from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image
from .model import DigitCNN

def load_model(weights: str, device: str = "cpu") -> DigitCNN:
    model = DigitCNN()
    model.load_state_dict(torch.load(weights, map_location=device))
    model.eval()
    return model

@torch.no_grad()
def predict_image(model: DigitCNN, path: str) -> int:
    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    img = tfm(Image.open(path)).unsqueeze(0)
    return int(model(img).argmax(dim=1).item())
