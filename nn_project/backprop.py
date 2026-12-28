"""Losses, backpropagation, the gradient check, and the weight update.

A loss belongs to one example; a cost is the average loss over the dataset; the
penalty is added to the cost and touches the weights only, never the biases.
"""

import numpy as np

from network import DERIVATIVES, forward_pass, number_of_layers

SMALL_NUMBER = 1e-12

def cross_entropy_for_one_example(probabilities, correct_class):
    """-log(probability the network gave to the correct class)."""
    return float(-np.log(probabilities[correct_class] + SMALL_NUMBER))

def cross_entropy_cost(probabilities, labels):
    """Average cross-entropy over a whole dataset."""
    correct = probabilities[np.arange(probabilities.shape[0]), labels]
    return float(-np.mean(np.log(correct + SMALL_NUMBER)))

def mean_squared_error_cost(predictions, targets):
    """Average squared difference between predictions and targets."""
    return float(np.mean((predictions - targets) ** 2))

def penalty_cost(parameters, penalty_type="none", penalty_strength=0.0, number_of_examples=1):
    """L2 adds strength/(2m) * sum(W^2), L1 adds strength/m * sum(|W|). Biases are not penalized."""
    if penalty_type in (None, "none") or penalty_strength == 0.0:
        return 0.0
    total = 0.0
    for name, value in parameters.items():
        if name.startswith("W"):
            total += np.sum(value ** 2 if penalty_type == "l2" else np.abs(value))
    if penalty_type == "l2":
        return float(penalty_strength / (2.0 * number_of_examples) * total)
    if penalty_type == "l1":
        return float(penalty_strength / number_of_examples * total)
    raise ValueError(f"Unknown penalty type: {penalty_type}")

def total_cost(parameters, predictions, labels_or_targets, loss="cross_entropy",
               penalty_type="none", penalty_strength=0.0):
    """Cost over the dataset plus the penalty."""
    if loss == "cross_entropy":
        data_cost = cross_entropy_cost(predictions, labels_or_targets)
    elif loss == "mean_squared_error":
        data_cost = mean_squared_error_cost(predictions, labels_or_targets)
    else:
        raise ValueError(f"Unknown loss: {loss}")
    return data_cost + penalty_cost(
        parameters, penalty_type, penalty_strength, predictions.shape[0]
    )

def backward_pass(parameters, cache, targets, hidden_activation="relu",
                  output_activation="softmax", loss="cross_entropy",
                  penalty_type="none", penalty_strength=0.0):
    """dCost/dW and dCost/db for every layer. targets is the one-hot matrix.

    The error starts at the output layer and is pushed backwards: through the
    weights of the layer, through the dropout mask used in the forward pass, and
    through the derivative of the hidden activation.
    """
    total_layers = number_of_layers(parameters)
    activations, pre_activations, masks = (
        cache["activations"], cache["pre_activations"], cache["dropout_masks"],
    )
    number_of_examples = activations[0].shape[0]
    output = activations[-1]

    if output_activation == "softmax" and loss == "cross_entropy":
        delta = (output - targets) / number_of_examples  # softmax and cross-entropy cancel out
    elif loss == "mean_squared_error":
        delta = (2.0 * (output - targets) / number_of_examples
                 * DERIVATIVES[output_activation](pre_activations[-1]))
    else:
        raise ValueError(f"Unsupported combination: {output_activation} with {loss}")

    gradients = {}
    for layer in range(total_layers, 0, -1):
        gradients[f"dW{layer}"] = activations[layer - 1].T @ delta
        gradients[f"db{layer}"] = np.sum(delta, axis=0)
        if penalty_strength != 0.0 and penalty_type in ("l1", "l2"):
            weights = parameters[f"W{layer}"]
            gradients[f"dW{layer}"] += penalty_strength / number_of_examples * (
                weights if penalty_type == "l2" else np.sign(weights)
            )
        if layer > 1:
            delta = delta @ parameters[f"W{layer}"].T
            if masks[layer - 2] is not None:
                delta = delta * masks[layer - 2]
            delta = delta * DERIVATIVES[hidden_activation](pre_activations[layer - 2])
    return gradients

def compute_cost_and_gradients(parameters, inputs, targets, hidden_activation="relu",
                               output_activation="softmax", loss="cross_entropy",
                               penalty_type="none", penalty_strength=0.0,
                               dropout_rate=0.0, rng=None):
    """One forward pass, the cost, one backward pass. Training and the gradient check both use it."""
    cache = forward_pass(parameters, inputs, hidden_activation, output_activation, dropout_rate, rng)
    output = cache["activations"][-1]
    labels = targets.argmax(axis=1) if loss == "cross_entropy" else targets
    cost = total_cost(parameters, output, labels, loss, penalty_type, penalty_strength)
    gradients = backward_pass(parameters, cache, targets, hidden_activation,
                              output_activation, loss, penalty_type, penalty_strength)
    return cost, gradients, cache

def numerical_gradient(cost_function, parameters, epsilon=1e-5):
    """Estimate every derivative as (cost(w + e) - cost(w - e)) / 2e."""
    gradients = {}
    for name, value in parameters.items():
        gradient = np.zeros_like(value, dtype=float)
        for index in np.ndindex(value.shape):
            original = value[index]
            value[index] = original + epsilon
            cost_plus = cost_function(parameters)
            value[index] = original - epsilon
            cost_minus = cost_function(parameters)
            value[index] = original
            gradient[index] = (cost_plus - cost_minus) / (2.0 * epsilon)
        gradients["d" + name] = gradient
    return gradients

def gradient_check(parameters, inputs, labels, hidden_activation="relu",
                   output_activation="softmax", loss="cross_entropy",
                   penalty_type="none", penalty_strength=0.0, epsilon=1e-5):
    """Compare backpropagation with the numerical gradient.

    The relative error is |analytic - numeric| / (|analytic| + |numeric|); a value
    around 1e-9 is rounding error, which means the two methods agree.
    """
    number_of_outputs = parameters[f"W{number_of_layers(parameters)}"].shape[1]
    if output_activation == "softmax":
        targets = np.eye(number_of_outputs)[labels]
    else:
        targets = labels.reshape(-1, 1).astype(float)

    def cost_function(current_parameters):
        output = forward_pass(current_parameters, inputs, hidden_activation, output_activation)[
            "activations"][-1]
        return total_cost(current_parameters, output,
                          labels if loss == "cross_entropy" else targets,
                          loss, penalty_type, penalty_strength)

    _, analytic, _ = compute_cost_and_gradients(
        parameters, inputs, targets, hidden_activation, output_activation,
        loss, penalty_type, penalty_strength,
    )
    numeric = numerical_gradient(cost_function, parameters, epsilon)

    errors = {}
    for name, analytic_gradient in analytic.items():
        denominator = np.maximum(1e-8, np.abs(analytic_gradient) + np.abs(numeric[name]))
        errors[name] = float(np.max(np.abs(analytic_gradient - numeric[name]) / denominator))
    return {
        "largest_relative_error": max(errors.values()),
        "errors_per_parameter": errors,
        "number_of_parameters_checked": int(sum(value.size for value in parameters.values())),
    }

def update_parameters(parameters, gradients, learning_rate):
    """The update rule: w <- w - learning_rate * dCost/dw, and the same for b."""
    return {name: value - learning_rate * gradients["d" + name] for name, value in parameters.items()}
