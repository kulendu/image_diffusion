import math
import matplotlib.pyplot as plt
from dataset import Data_Loader


def plot_samples(num_samples=16):
    dl = Data_Loader(batch_size=max(num_samples, 1))
    loader = dl.load_mnist_data()

    images, labels = next(iter(loader))
    images = images[:num_samples]
    labels = labels[:num_samples]

    # Undo normalization from dataset.py: Normalize((0.5,), (0.5,))
    images = images * 0.5 + 0.5

    cols = int(math.sqrt(num_samples))
    rows = math.ceil(num_samples / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for idx in range(num_samples):
        axes[idx].imshow(images[idx].squeeze(), cmap="gray")
        axes[idx].set_title(f"Label: {labels[idx].item()}")
        axes[idx].axis("off")

    for idx in range(num_samples, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_samples(64)
