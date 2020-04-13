import torch
from mnist_cnn.model import DigitCNN

def test_forward_shape():
    m = DigitCNN()
    x = torch.randn(4, 1, 28, 28)
    y = m(x)
    assert y.shape == (4, 10)
