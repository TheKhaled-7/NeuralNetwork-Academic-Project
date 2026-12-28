"""Load the handwritten-digits dataset and split it into train / validation / test.

The data is data/digits.csv: one row per example. The first column is the correct
digit (0-9), the next 64 columns are the 8x8 pixels of the image, values 0 to 16.
"""

import os

import numpy as np

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "digits.csv")

NUMBER_OF_CLASSES = 10
IMAGE_SIDE = 8
NUMBER_OF_PIXELS = 64
LARGEST_PIXEL_VALUE = 16.0

def load_digits(data_file=DATA_FILE):
    """Return (raw_pixels, labels), with the pixels still in their 0..16 range."""
    table = np.loadtxt(data_file, delimiter=",", skiprows=1)
    labels = table[:, 0].astype(int)
    raw_pixels = table[:, 1:]
    return raw_pixels, labels

def prepare_features(raw_pixels):
    """Scale the pixels from 0..16 to 0..1.

    This is the only preprocessing in the project and it lives in one place, so
    training and prediction cannot disagree.
    """
    return np.asarray(raw_pixels, dtype=float) / LARGEST_PIXEL_VALUE

def split_train_validation_test(
    raw_pixels, labels, train_fraction=0.6, validation_fraction=0.2, seed=42
):
    """Split the data, keeping the class balance the same in all three parts."""
    rng = np.random.default_rng(seed)
    parts = {"train": [], "validation": [], "test": []}

    for digit in range(NUMBER_OF_CLASSES):
        indices = np.flatnonzero(labels == digit)
        rng.shuffle(indices)
        number_of_training = int(round(train_fraction * len(indices)))
        number_of_validation = int(round(validation_fraction * len(indices)))
        parts["train"].append(indices[:number_of_training])
        parts["validation"].append(indices[number_of_training : number_of_training + number_of_validation])
        parts["test"].append(indices[number_of_training + number_of_validation :])

    chosen = {name: np.concatenate(index_list) for name, index_list in parts.items()}
    return (
        raw_pixels[chosen["train"]],
        labels[chosen["train"]],
        raw_pixels[chosen["validation"]],
        labels[chosen["validation"]],
        raw_pixels[chosen["test"]],
        labels[chosen["test"]],
    )

def take_subset(raw_pixels, labels, number_of_examples, seed=0):
    """Take a small, class-balanced subset. Section 3 uses it to force overfitting."""
    rng = np.random.default_rng(seed)
    per_class = max(1, number_of_examples // NUMBER_OF_CLASSES)
    chosen = []
    for digit in range(NUMBER_OF_CLASSES):
        indices = np.flatnonzero(labels == digit)
        rng.shuffle(indices)
        chosen.append(indices[:per_class])
    chosen = np.concatenate(chosen)
    rng.shuffle(chosen)
    return raw_pixels[chosen], labels[chosen]

def image_from_pixels(pixels):
    """Turn one row of 64 pixel values into an 8x8 image for plotting."""
    return np.asarray(pixels, dtype=float).reshape(IMAGE_SIDE, IMAGE_SIDE)
