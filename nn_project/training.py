"""Training with plain gradient descent.

One iteration: a forward pass over the whole training set, the cost and the
gradients, then one update of every weight and bias. Because the cost uses the
whole set before each update this is full-batch gradient descent: the simplest
version, no shuffling, and two runs with the same seed give the same numbers.
"""

import numpy as np

from backprop import compute_cost_and_gradients, update_parameters
from network import forward_pass, number_of_layers, predict_labels

def one_hot(labels, number_of_classes):
    """Class numbers to a matrix of 0s with a single 1 per row."""
    return np.eye(number_of_classes)[np.asarray(labels, dtype=int)]

def error_rate(parameters, inputs, labels, hidden_activation="relu", output_activation="softmax"):
    """Fraction of examples the network gets wrong."""
    return float(np.mean(predict_labels(parameters, inputs, hidden_activation, output_activation) != labels))

def dataset_cost(parameters, inputs, labels, hidden_activation, output_activation, loss):
    """Cost over a dataset, with no penalty and no dropout: the honest measurement."""
    output = forward_pass(parameters, inputs, hidden_activation, output_activation)["activations"][-1]
    if loss == "cross_entropy":
        return float(-np.mean(np.log(output[np.arange(output.shape[0]), labels] + 1e-12)))
    return float(np.mean((output - one_hot(labels, output.shape[1])) ** 2))

def train_network(parameters, inputs, labels, validation_inputs, validation_labels,
                  number_of_iterations=300, learning_rate=0.1, hidden_activation="relu",
                  output_activation="softmax", loss="cross_entropy", penalty_type="none",
                  penalty_strength=0.0, dropout_rate=0.0, seed=0, record_every=1):
    """Train and return (parameters, history).

    The history records the cost and the error in percent, for the training set
    and for the validation set. Validation is always measured with dropout off.
    """
    targets = one_hot(labels, parameters[f"W{number_of_layers(parameters)}"].shape[1])
    rng = np.random.default_rng(seed)
    history = {"iteration": [], "train_cost": [], "validation_cost": [],
               "train_error": [], "validation_error": []}

    def record(iteration):
        history["iteration"].append(iteration)
        history["train_cost"].append(dataset_cost(parameters, inputs, labels,
                                                  hidden_activation, output_activation, loss))
        history["validation_cost"].append(dataset_cost(parameters, validation_inputs, validation_labels,
                                                       hidden_activation, output_activation, loss))
        history["train_error"].append(100.0 * error_rate(parameters, inputs, labels,
                                                         hidden_activation, output_activation))
        history["validation_error"].append(100.0 * error_rate(parameters, validation_inputs,
                                                              validation_labels, hidden_activation,
                                                              output_activation))

    record(0)
    for iteration in range(1, number_of_iterations + 1):
        _, gradients, _ = compute_cost_and_gradients(
            parameters, inputs, targets, hidden_activation, output_activation, loss,
            penalty_type, penalty_strength, dropout_rate, rng,
        )
        parameters = update_parameters(parameters, gradients, learning_rate)
        if iteration % record_every == 0:
            record(iteration)
    return parameters, history
