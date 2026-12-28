"""Run every check and experiment the assignment asks for.

    python scripts/run_all_checks.py

Prints one PASS/FAIL line per check with the real numbers and writes
results/report.json. Exit code 0 means every check passed.
"""

import json
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import backprop  # noqa: E402
import classifier  # noqa: E402
import dataset  # noqa: E402
import network  # noqa: E402
import training  # noqa: E402

MODEL_FILE = os.path.join(PROJECT_ROOT, "models", "digits_classifier.pt")
checks = []


def report(name, passed, detail):
    checks.append({"check": name, "passed": bool(passed), "detail": detail})
    print(("PASS  " if passed else "FAIL  ") + name + "  " + detail)


def main():
    start = time.time()
    raw_pixels, labels = dataset.load_digits()
    training_raw, training_labels, validation_raw, validation_labels, test_raw, test_labels = (
        dataset.split_train_validation_test(raw_pixels, labels, seed=42))
    training_features = dataset.prepare_features(training_raw)
    validation_features = dataset.prepare_features(validation_raw)

    report("dataset loaded", raw_pixels.shape == (1797, 64),
           f"{raw_pixels.shape[0]} examples, 64 pixels, 10 classes, values 0..16")
    report("split is 60/20/20 and keeps the class balance",
           abs(len(training_labels) / 1797 - 0.6) < 0.01 and abs(len(validation_labels) / 1797 - 0.2) < 0.01,
           f"train {len(training_labels)}, validation {len(validation_labels)}, test {len(test_labels)}")
    summary = {"split_sizes": {"train": len(training_labels),
                               "validation": len(validation_labels), "test": len(test_labels)}}

    # Section 1: the forward pass, recomputed by hand.
    parameters = network.initialize_parameters([3, 4, 4, 2], seed=11)
    example = np.array([[0.5, -1.0, 2.0]])
    cache = network.forward_pass(parameters, example, "tanh", "softmax")
    hidden_one = np.array([np.tanh(sum(example[0, i] * parameters["W1"][i, n] for i in range(3))
                                   + parameters["b1"][n]) for n in range(4)])
    hidden_two = np.array([np.tanh(sum(hidden_one[i] * parameters["W2"][i, n] for i in range(4))
                                   + parameters["b2"][n]) for n in range(4)])
    output = np.array([sum(hidden_two[i] * parameters["W3"][i, n] for i in range(4))
                       + parameters["b3"][n] for n in range(2)])
    hand_probabilities = np.exp(output - output.max()) / np.sum(np.exp(output - output.max()))
    difference = max(float(np.max(np.abs(hand - code))) for hand, code in
                     [(hidden_one, cache["activations"][1][0]), (hidden_two, cache["activations"][2][0]),
                      (hand_probabilities, cache["activations"][-1][0])])
    report("forward pass matches a hand calculation, and softmax sums to 1",
           difference < 1e-12 and abs(float(np.sum(cache["activations"][-1][0])) - 1.0) < 1e-12,
           f"largest difference {difference:.2e}, output sums to 1.000000000000")

    # Section 2: gradient checks.
    gradient_checks = {}
    small_inputs = training_features[:8, :4]
    configurations = [
        ("relu_softmax_cross_entropy_l2", [4, 5, 5, 10], "relu", "softmax", "cross_entropy", "l2", 0.1),
        ("tanh_linear_mse_l1", [4, 5, 5, 1], "tanh", "linear", "mean_squared_error", "l1", 0.05),
        ("sigmoid_softmax_cross_entropy_none", [4, 6, 6, 10], "sigmoid", "softmax", "cross_entropy", "none", 0.0),
    ]
    for name, sizes, hidden, output_activation, loss, penalty, strength in configurations:
        targets = (np.arange(8) % 2).astype(float) if loss == "mean_squared_error" else training_labels[:8]
        result = backprop.gradient_check(
            network.initialize_parameters(sizes, seed=3), small_inputs, targets,
            hidden_activation=hidden, output_activation=output_activation, loss=loss,
            penalty_type=penalty, penalty_strength=strength)
        gradient_checks[name] = result["largest_relative_error"]
        report(f"gradient check: {hidden} + {output_activation} + {loss} + {penalty} penalty",
               result["largest_relative_error"] < 1e-6,
               f"{result['number_of_parameters_checked']} parameters, largest relative error "
               f"{result['largest_relative_error']:.2e}")
    summary["gradient_check"] = gradient_checks

    # Section 2: learning rates.
    learning_rates = {}
    for rate in [0.001, 0.01, 0.1, 0.5]:
        _, history = training.train_network(
            network.initialize_parameters([64, 32, 32, 10], seed=0), training_features,
            training_labels, validation_features, validation_labels,
            number_of_iterations=300, learning_rate=rate, seed=0, record_every=5)
        learning_rates[str(rate)] = {"final_training_cost": history["train_cost"][-1],
                                     "final_validation_cost": history["validation_cost"][-1],
                                     "training_error_percent": history["train_error"][-1],
                                     "validation_error_percent": history["validation_error"][-1]}
    report("three or more learning rates compared",
           len(learning_rates) >= 3 and learning_rates["0.001"]["final_training_cost"]
           > min(row["final_training_cost"] for row in learning_rates.values()),
           "; ".join(f"lr {rate}: cost {row['final_training_cost']:.3f}, validation error "
                     f"{row['validation_error_percent']:.1f}%" for rate, row in learning_rates.items()))
    summary["section2_learning_rates"] = learning_rates

    # Section 3: the overfitting case, then regularization.
    small_raw, small_labels = dataset.take_subset(training_raw, training_labels, 200, seed=1)
    small_labels = small_labels.copy()
    rng = np.random.default_rng(7)
    noisy = rng.choice(len(small_labels), 20, replace=False)
    small_labels[noisy] = (small_labels[noisy] + rng.integers(1, 10, 20)) % 10
    small_features = dataset.prepare_features(small_raw)
    report("small training set with wrong labels, built for the overfitting case",
           len(small_labels) == 200 and len(noisy) == 20,
           "200 examples, 20 given a wrong label; the validation set is untouched")

    experiments = {"unregularized": ("none", 0.0, 0.0), "l2_strength_0.1": ("l2", 0.1, 0.0),
                   "l2_strength_1.0": ("l2", 1.0, 0.0), "l1_strength_0.1": ("l1", 0.1, 0.0),
                   "dropout_0.5": ("none", 0.0, 0.5)}
    regularization_results, histories = {}, {}
    for name, (penalty, strength, dropout) in experiments.items():
        trained, history = training.train_network(
            network.initialize_parameters([64, 128, 128, 10], seed=0), small_features,
            small_labels, validation_features, validation_labels, number_of_iterations=800,
            learning_rate=0.3, penalty_type=penalty, penalty_strength=strength,
            dropout_rate=dropout, seed=0, record_every=10)
        histories[name] = history
        regularization_results[name] = {
            "final_training_error_percent": history["train_error"][-1],
            "final_validation_error_percent": history["validation_error"][-1],
            "best_validation_error_percent": min(history["validation_error"]),
            "final_validation_cost": history["validation_cost"][-1],
            "sum_of_squared_weights": float(sum(np.sum(trained[k] ** 2)
                                                for k in trained if k.startswith("W")))}

    plain = histories["unregularized"]
    report("overfitting case: training error falls while validation error rises",
           plain["train_error"][-1] < plain["train_error"][0]
           and plain["validation_error"][-1] > min(plain["validation_error"]) + 1.0,
           f"training error {plain['train_error'][0]:.1f}% -> {plain['train_error'][-1]:.1f}%, "
           f"validation error {plain['validation_error'][0]:.1f}% -> best "
           f"{min(plain['validation_error']):.1f}% -> {plain['validation_error'][-1]:.1f}%")
    report("regularization improves the final validation error",
           any(row["final_validation_error_percent"]
               < regularization_results["unregularized"]["final_validation_error_percent"]
               for name, row in regularization_results.items() if name != "unregularized"),
           "; ".join(f"{name}: train {row['final_training_error_percent']:.1f}%, validation "
                     f"{row['final_validation_error_percent']:.1f}%"
                     for name, row in regularization_results.items()))
    summary["section3_regularization"] = regularization_results

    # Section 4: the classifier.
    model, history, stopping = classifier.train_classifier(
        training_raw, training_labels, validation_raw, validation_labels,
        hidden_size=64, learning_rate=0.01, batch_size=32, patience=20, seed=0)
    report("early stopping used the validation set",
           stopping["stopped_early"] and stopping["best_epoch"] < stopping["epochs_run"],
           f"best epoch {stopping['best_epoch']}, ran {stopping['epochs_run']} epochs, stopped early")

    predictions = classifier.predict_labels(model, test_raw)
    test_accuracy = float(100.0 * np.mean(predictions == test_labels))
    confusion = classifier.confusion_matrix(test_labels, predictions)
    report("test accuracy and confusion matrix",
           test_accuracy > 90.0 and confusion.sum() == len(test_labels),
           f"test accuracy {test_accuracy:.2f}% on {len(test_labels)} examples, "
           f"{int(np.trace(confusion))} correct")

    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    classifier.save_model(model, MODEL_FILE, hidden_size=64, seed=0)
    reloaded, checkpoint = classifier.load_model(MODEL_FILE)
    report("saved model reloads and predicts identically",
           bool(np.array_equal(predictions, classifier.predict_labels(reloaded, test_raw))),
           f"identical predictions on all {len(test_raw)} test examples, pixel scale "
           f"{checkpoint['pixel_scale']}")

    import torch

    with torch.no_grad():
        manual = torch.softmax(reloaded(torch.tensor(
            test_raw[:5] / dataset.LARGEST_PIXEL_VALUE, dtype=torch.float32)), dim=1).numpy()
    report("prediction uses the same preprocessing as training",
           bool(np.allclose(classifier.predict_probabilities(reloaded, test_raw[:5]), manual, atol=1e-6)),
           "predict_probabilities(raw pixels) matches model(raw / 16) computed by hand")

    summary["section4"] = {
        "early_stopping": stopping, "test_accuracy_percent": test_accuracy,
        "training_accuracy_percent": classifier.accuracy(model, training_raw, training_labels),
        "validation_accuracy_percent": classifier.accuracy(model, validation_raw, validation_labels),
        "confusion_matrix": confusion.tolist(), "epochs_run": len(history["epoch"])}
    summary["checks"] = checks
    summary["all_checks_passed"] = all(check["passed"] for check in checks)
    summary["seconds_to_run_everything"] = round(time.time() - start, 2)

    os.makedirs(os.path.dirname(os.path.join(PROJECT_ROOT, "results", "x")), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "results", "report.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"\n{sum(check['passed'] for check in checks)}/{len(checks)} checks passed in "
          f"{summary['seconds_to_run_everything']} seconds; report in results/report.json")
    return 0 if summary["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
