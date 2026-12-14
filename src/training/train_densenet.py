import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn

from torchvision.models import (
    densenet121,
    DenseNet121_Weights
)

from torch.optim import AdamW

from src.config import CHECKPOINTS_DIR, TARGETS
from src.data.dataset import (
    train_loader,
    val_loader,
    train_df
)


# ============================================================
# CONFIGURATION
# ============================================================

CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = len(TARGETS)

EPOCHS = 10

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

BEST_MODEL_PATH = str(
    CHECKPOINTS_DIR / "best_densenet121.pth"
)

LAST_CHECKPOINT_PATH = str(
    CHECKPOINTS_DIR / "last_densenet121.pth"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("DenseNet-121 Training")
print("=" * 60)

print("\nDevice:", device)

if torch.cuda.is_available():

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

pos_weights = []

print("\nClass weights:")

for disease in TARGETS:

    positive = train_df[disease].sum()

    negative = (
        len(train_df)
        - positive
    )

    weight = (
        negative / positive
    )

    pos_weights.append(weight)

    print(
        f"{disease}: "
        f"positive={positive}, "
        f"negative={negative}, "
        f"pos_weight={weight:.2f}"
    )


pos_weight = torch.tensor(
    pos_weights,
    dtype=torch.float32
).to(device)


# ============================================================
# LOAD DENSENET-121
# ============================================================

print("\nLoading DenseNet-121...")

model = densenet121(
    weights=DenseNet121_Weights.DEFAULT
)

model.classifier = nn.Linear(
    model.classifier.in_features,
    NUM_CLASSES
)

model = model.to(device)

print("DenseNet-121 ready.")

print(
    "Output classes:",
    TARGETS
)


# ============================================================
# LOSS
# ============================================================

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# MIXED PRECISION
# ============================================================

use_amp = torch.cuda.is_available()

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=use_amp
)


# ============================================================
# CHECKPOINT VARIABLES
# ============================================================

start_epoch = 0

best_val_loss = float("inf")


# ============================================================
# RESUME CHECKPOINT
# ============================================================

if os.path.exists(
    LAST_CHECKPOINT_PATH
):

    print("\n" + "=" * 60)
    print("Previous checkpoint found!")
    print("=" * 60)

    checkpoint = torch.load(
        LAST_CHECKPOINT_PATH,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    start_epoch = checkpoint["epoch"]

    best_val_loss = checkpoint[
        "best_val_loss"
    ]

    print(
        f"Resuming from epoch "
        f"{start_epoch + 1}"
    )

    print(
        f"Previous best validation loss: "
        f"{best_val_loss:.4f}"
    )

else:

    print(
        "\nNo previous checkpoint found."
    )

    print(
        "Starting training from Epoch 1."
    )


# ============================================================
# TRAINING
# ============================================================

for epoch in range(
    start_epoch,
    EPOCHS
):

    print("\n" + "=" * 60)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_train_loss = 0.0


    for batch_index, (
        images,
        labels
    ) in enumerate(train_loader):

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )


        with torch.amp.autocast(
            "cuda",
            enabled=use_amp
        ):

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )


        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()


        running_train_loss += (
            loss.item()
        )


        if (
            batch_index + 1
        ) % 100 == 0:

            print(
                f"Training batch "
                f"{batch_index + 1}/"
                f"{len(train_loader)} "
                f"- Loss: "
                f"{loss.item():.4f}"
            )


    train_loss = (
        running_train_loss
        / len(train_loader)
    )


    # --------------------------------------------------------
    # VALIDATION LOSS
    # --------------------------------------------------------

    model.eval()

    running_val_loss = 0.0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(
                device,
                non_blocking=True
            )

            labels = labels.to(
                device,
                non_blocking=True
            )


            with torch.amp.autocast(
                "cuda",
                enabled=use_amp
            ):

                outputs = model(
                    images
                )

                loss = criterion(
                    outputs,
                    labels
                )


            running_val_loss += (
                loss.item()
            )


    val_loss = (
        running_val_loss
        / len(val_loader)
    )


    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\nEpoch results:")

    print(
        f"Training Loss:   "
        f"{train_loss:.4f}"
    )

    print(
        f"Validation Loss: "
        f"{val_loss:.4f}"
    )


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "targets":
                    TARGETS,

                "val_loss":
                    val_loss,

                "epoch":
                    epoch + 1
            },
            BEST_MODEL_PATH
        )

        print(
            "\nBest model saved!"
        )

        print(
            f"Best validation loss: "
            f"{best_val_loss:.4f}"
        )

        print(
            f"Saved to: "
            f"{BEST_MODEL_PATH}"
        )

    else:

        print(
            "\nNo improvement."
        )

        print(
            f"Best validation loss: "
            f"{best_val_loss:.4f}"
        )


    # --------------------------------------------------------
    # SAVE LAST CHECKPOINT
    # --------------------------------------------------------

    torch.save(
        {
            "epoch":
                epoch + 1,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scaler_state_dict":
                scaler.state_dict(),

            "best_val_loss":
                best_val_loss,

            "current_val_loss":
                val_loss,

            "targets":
                TARGETS
        },
        LAST_CHECKPOINT_PATH
    )

    print(
        "\nCheckpoint saved:"
    )

    print(
        LAST_CHECKPOINT_PATH
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 60)

print(
    "DenseNet-121 training completed."
)

print("=" * 60)

print(
    f"Best validation loss: "
    f"{best_val_loss:.4f}"
)

print(
    f"Best model: "
    f"{BEST_MODEL_PATH}"
)