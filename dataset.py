import numpy as np
import cv2
import matplotlib.pyplot as plt
from dataclasses import dataclass

@dataclass # @dataclass helps to bypass broilerplate func like: __init__()
class GenerateData:
    def make_circle(size: int):
        img = np.zeros((size, size), dtype=np.float32)
        # Random center and radius (same ranges as the original)
        # center_x = np.random.randint(int(size * 0.3), int(size * 0.7))
        # center_y = np.random.randint(int(size * 0.3), int(size * 0.7))
        center_x = int(size/2)
        center_y = int(size/2)
        radius  = np.random.randint(int(size * 0.2), int(size * 0.35) + 1) 

        cv2.circle(img, center=(center_x, center_y), radius=radius, color=1.0, thickness=-1)

        # Normalize to [-1, +1]
        return img * 2.0 - 1.0

    def make_square(size: int):
        img = np.zeros((size, size), dtype=np.float32)

        # Random center and half-side length
        cx = np.random.randint(int(size * 0.3), int(size * 0.7))
        cy = np.random.randint(int(size * 0.3), int(size * 0.7))
        half = np.random.randint(int(size * 0.2), int(size * 0.35) + 1)

        # Compute top-left and bottom-right corners from the center
        top_left     = (cx - half, cy - half)
        bottom_right = (cx + half, cy + half)

        cv2.rectangle(img, top_left, bottom_right, color=1.0, thickness=-1)

        # Normalize to [-1, +1]
        return img * 2.0 - 1.0

if __name__ == "__main__":
    circle = GenerateData.make_circle(size=16)
    # square = GenerateData.make_square(size=16)
    plt.imshow(circle, cmap='gray')
    # plt.imshow(square, cmap='gray', vmin=-1, vmax=1)
    plt.show()