import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Device detected: {device}")

def load_mnist_data(
    batch_size: int = 64,
    root: str = "./data",
    train: bool = True,
    shuffle: bool = True,
    num_workers: int = 2
):
    # .Compose() helps in applying multiple transformations at once
    transformations = transforms.Compose([ 
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.MNIST(root=root, train=train, download=True, transform=transformations)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return loader

# visualize one of the sample (cross-check)
def viz_example(loader):
    import matplotlib.pyplot as plt

    for images, labels in loader:
        image = images[0]
        label = labels[0]
        # undo normalization
        image = image * 0.5 + 0.5
g        # remove channel dimension
        image = image.squeeze()
        
        plt.imshow(image, cmap="gray")
        plt.title(f"Label: {label.item()}")
        plt.xlabel(f"Label: {label}")
        plt.axis("off")
        plt.show()
        
        break 


loader = load_mnist_data()
viz_example(loader)

