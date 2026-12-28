"""Activations, weight initialisation and the forward pass.

A network is a list of layer sizes, for example [64, 32, 10]. The parameters are
a plain dictionary: W1, b1 for layer 1, W2, b2 for layer 2, and so on. W1 has
shape (neurons before, neurons here), so z = a @ W + b is the multiply-add from
the lecture.
"""

import numpy as np

def relu(z):
    return np.maximum(0.0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    return 1.0 - np.tanh(z) ** 2

def linear(z):
    return z

def linear_derivative(z):
    return np.ones_like(z)

def softmax(z):
    """Scores to probabilities that add up to 1. The maximum is subtracted first so exp() cannot overflow."""
    shifted = z - np.max(z, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=-1, keepdims=True)

ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "linear": linear,
    "softmax": softmax,
}

DERIVATIVES = {
    "relu": relu_derivative,
    "sigmoid": sigmoid_derivative,
    "tanh": tanh_derivative,
    "linear": linear_derivative,
}

def number_of_layers(parameters):
    """How many layers do a multiply-add."""
    return len(parameters) // 2

def initialize_parameters(layer_sizes, seed=0):
    """Random weights, zero biases. Standard deviation sqrt(2 / inputs) keeps values from shrinking or exploding."""
    rng = np.random.default_rng(seed)
    parameters = {}
    for layer in range(1, len(layer_sizes)):
        parameters[f"W{layer}"] = rng.normal(
            0.0,
            np.sqrt(2.0 / layer_sizes[layer - 1]),
            size=(layer_sizes[layer - 1], layer_sizes[layer]),
        )
        parameters[f"b{layer}"] = np.zeros(layer_sizes[layer])
    return parameters

def forward_pass(
    parameters,
    inputs,
    hidden_activation="relu",
    output_activation="softmax",
    dropout_rate=0.0,
    rng=None,
):
    """Run the inputs through the whole network.

    Returns the inputs, the z values, the a values, and the dropout masks.
    Dropout is off while dropout_rate is 0. When it is on, each hidden
    activation is kept with probability (1 - rate) and the kept values are
    divided by (1 - rate), so the average size of the activations is unchanged
    and nothing has to be rescaled at test time.
    """
    inputs = np.asarray(inputs, dtype=float)
    total_layers = number_of_layers(parameters)

    activations = [inputs]
    pre_activations = []
    dropout_masks = []
    current = inputs

    for layer in range(1, total_layers + 1):
        z = current @ parameters[f"W{layer}"] + parameters[f"b{layer}"]
        pre_activations.append(z)

        if layer == total_layers:
            current = ACTIVATIONS[output_activation](z)
            dropout_masks.append(None)
        else:
            current = ACTIVATIONS[hidden_activation](z)
            mask = None
            if dropout_rate > 0.0:
                if rng is None:
                    raise ValueError("Dropout needs a random generator (rng).")
                keep_probability = 1.0 - dropout_rate
                mask = (rng.random(current.shape) < keep_probability) / keep_probability
                current = current * mask
            dropout_masks.append(mask)

        activations.append(current)

    return {
        "inputs": inputs,
        "pre_activations": pre_activations,
        "activations": activations,
        "dropout_masks": dropout_masks,
    }

def predict_labels(parameters, inputs, hidden_activation="relu", output_activation="softmax"):
    """The predicted class for every row of inputs."""
    output = forward_pass(parameters, inputs, hidden_activation, output_activation)["activations"][-1]
    if output_activation == "softmax":
        return np.argmax(output, axis=1)
    return (output[:, 0] > 0.0).astype(int)
