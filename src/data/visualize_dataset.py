import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import torch

from src.data.dataset import train_dataset


# ============================================================
# 1. LABEL NAMES
# ============================================================

TARGETS = [
    "Pneumonia",
    "Nodule",
    "Mass",
    "Effusion"
]


# ============================================================
# 2. GET SOME IMAGES
# ============================================================

num_images = 6

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

axes = axes.flatten()


# ============================================================
# 3. DISPLAY IMAGES
# ============================================================

for i in range(num_images):

    image, labels = train_dataset[i]

    # Convert from:
    # [Channels, Height, Width]
    #
    # to:
    # [Height, Width, Channels]

    image = image.permute(1, 2, 0)

    # Undo normalization approximately
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    image = image * std + mean

    # Keep pixel values between 0 and 1
    image = torch.clamp(image, 0, 1)

    axes[i].imshow(image)

    # Find positive labels
    positive_labels = [
        TARGETS[j]
        for j in range(len(TARGETS))
        if labels[j] == 1
    ]

    if len(positive_labels) == 0:
        label_text = "No target finding"
    else:
        label_text = ", ".join(positive_labels)

    axes[i].set_title(
        f"Labels: {label_text}"
    )

    axes[i].axis("off")


plt.tight_layout()

plt.show()