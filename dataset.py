import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from dataclasses import dataclass

@dataclass
class Data_Loader:
    batch_size: int = 64
    root: str = "./data"
    train: bool = True
    shuffle: bool = True
    num_workers: int = 0

    def load_mnist_data(self):
        # .Compose() helps in applying multiple transformations at once
        transformations = transforms.Compose([ 
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        dataset = datasets.MNIST(root=self.root, train=self.train, download=True, transform=transformations)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
        )

        return loader


if __name__ == "__main__":
    dl = Data_Loader()
    loader = dl.load_mnist_data()
