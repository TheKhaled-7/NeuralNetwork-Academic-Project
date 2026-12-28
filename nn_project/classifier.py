"""Section 4: the classification task, built with PyTorch.

Sections 1 to 3 implement the mathematics by hand; section 4 is the part where
the assignment allows a framework. The network has the same shape as the
hand-written one: 64 inputs, two hidden layers of 64 with ReLU, 10 outputs.
"""

import numpy as np
import torch
import torch.nn as nn

from dataset import LARGEST_PIXEL_VALUE, NUMBER_OF_CLASSES, NUMBER_OF_PIXELS, prepare_features

class DigitsClassifier(nn.Module):
    """A small fully connected network for 8x8 digit images."""

    def __init__(self, hidden_size=64):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(NUMBER_OF_PIXELS, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, NUMBER_OF_CLASSES),
        )

    def forward(self, features):
        return self.layers(features)

def train_classifier(
    raw_training_pixels,
    training_labels,
    raw_validation_pixels,
    validation_labels,
    hidden_size=64,
    learning_rate=0.01,
    batch_size=32,
    maximum_epochs=200,
    patience=20,
    seed=0,
):
    """Train with early stopping and return (model, history, summary).

    After every epoch the validation loss is measured. If it has not improved
    for `patience` epochs in a row, training stops and the weights from the best
    epoch are restored. The test set is never used here, so the test score stays
    an honest measurement.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    training_features = prepare_features(raw_training_pixels)
    validation_features = prepare_features(raw_validation_pixels)
    training_inputs = torch.tensor(training_features, dtype=torch.float32)
    training_targets = torch.tensor(np.asarray(training_labels), dtype=torch.long)
    validation_inputs = torch.tensor(validation_features, dtype=torch.float32)
    validation_targets = torch.tensor(np.asarray(validation_labels), dtype=torch.long)

    model = DigitsClassifier(hidden_size)
    loss_function = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)

    history = {
        "epoch": [],
        "training_loss": [],
        "validation_loss": [],
        "training_accuracy": [],
        "validation_accuracy": [],
    }
    best_validation_loss = float("inf")
    best_epoch = 0
    best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    epochs_without_improvement = 0
    stopped_early = False

    for epoch in range(1, maximum_epochs + 1):
        model.train()
        order = torch.randperm(training_inputs.shape[0], generator=generator)
        for start in range(0, training_inputs.shape[0], batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad()
            loss_function(model(training_inputs[batch]), training_targets[batch]).backward()
            optimiser.step()

        model.eval()
        with torch.no_grad():
            training_loss = float(loss_function(model(training_inputs), training_targets))
            validation_loss = float(loss_function(model(validation_inputs), validation_targets))

        history["epoch"].append(epoch)
        history["training_loss"].append(training_loss)
        history["validation_loss"].append(validation_loss)
        history["training_accuracy"].append(accuracy(model, raw_training_pixels, training_labels))
        history["validation_accuracy"].append(accuracy(model, raw_validation_pixels, validation_labels))

        if validation_loss < best_validation_loss - 1e-6:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                stopped_early = True
                break

    model.load_state_dict(best_weights)
    model.eval()

    summary = {
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "stopped_early": stopped_early,
        "patience": patience,
        "best_validation_loss": best_validation_loss,
    }
    return model, history, summary

def predict_probabilities(model, raw_pixels):
    """One probability per class, from the raw 0..16 pixels.

    prepare_features() is the same function the training data went through, so a
    prediction can never use different preprocessing.
    """
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(prepare_features(raw_pixels), dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()

def predict_labels(model, raw_pixels):
    return np.argmax(predict_probabilities(model, raw_pixels), axis=1)

def accuracy(model, raw_pixels, labels):
    """Percentage of correct predictions."""
    return float(100.0 * np.mean(predict_labels(model, raw_pixels) == np.asarray(labels)))

def confusion_matrix(true_labels, predicted_labels):
    """Rows are the true class, columns are the predicted class."""
    matrix = np.zeros((NUMBER_OF_CLASSES, NUMBER_OF_CLASSES), dtype=int)
    for true_label, predicted_label in zip(np.asarray(true_labels), np.asarray(predicted_labels)):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix

def save_model(model, file_path, hidden_size, seed=0):
    """Save the weights together with what is needed to reload them correctly."""
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden_size": hidden_size,
            "pixel_scale": LARGEST_PIXEL_VALUE,
            "class_names": [str(digit) for digit in range(NUMBER_OF_CLASSES)],
            "seed": seed,
        },
        file_path,
    )

def load_model(file_path):
    """Rebuild the model from disk and return (model, checkpoint).

    The saved preprocessing constant is checked against the one in the code, so
    a mismatch fails loudly instead of predicting with the wrong scaling.
    """
    checkpoint = torch.load(file_path, map_location="cpu")
    if float(checkpoint["pixel_scale"]) != float(LARGEST_PIXEL_VALUE):
        raise ValueError(
            f"Saved pixel scale {checkpoint['pixel_scale']} does not match the code "
            f"({LARGEST_PIXEL_VALUE})."
        )
    model = DigitsClassifier(checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
