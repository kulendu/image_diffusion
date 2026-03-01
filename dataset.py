import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Device detected: {device}")

# .Compose() helps in applying multiple transformations at once
transformations = transforms.Compose([ 
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transformations)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

