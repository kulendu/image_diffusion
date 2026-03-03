import torch


device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Device detected: {device}")