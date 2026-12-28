"""Neural Networks project: one application with the four sections.

Run with:  streamlit run app.py

1. Forward propagation            plain NumPy
2. Loss, backpropagation, update  plain NumPy
3. Regularization                 plain NumPy
4. Classification task            PyTorch

Every number on screen is computed live from the code in this folder.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import backprop
import classifier
import dataset
import network
import training

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "digits_classifier.pt")
st.set_page_config(page_title="Neural Networks project", layout="wide")


@st.cache_data
def load_data():
    """The dataset never changes, so load and split it once."""
    raw_pixels, labels = dataset.load_digits()
    training_raw, training_labels, validation_raw, validation_labels, test_raw, test_labels = (
        dataset.split_train_validation_test(raw_pixels, labels, seed=42))
    return dict(training_raw=training_raw, training_labels=training_labels, validation_raw=validation_raw,
                validation_labels=validation_labels, test_raw=test_raw, test_labels=test_labels)


def plot_curves(curves, title, y_label, x_label="iteration"):
    """One line per entry of {label: (x_values, y_values)}."""
    figure, axes = plt.subplots(figsize=(7.5, 3.6))
    for label, (x_values, y_values) in curves.items():
        axes.plot(x_values, y_values, label=label, linewidth=1.8)
    axes.set_title(title)
    axes.set_xlabel(x_label)
    axes.set_ylabel(y_label)
    axes.grid(alpha=0.3)
    axes.legend()
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------------
# Section 1: forward propagation
# ---------------------------------------------------------------------------


def section_one():
    st.header("1. Forward propagation")
    st.write("Each layer does a multiply-add and then an activation: z = a @ W + b, then a = activation(z).")

    left, right = st.columns(2)
    number_of_inputs = left.slider("Number of inputs", 2, 6, 3)
    hidden_layers = left.radio("Number of hidden layers", [2, 3], horizontal=True)
    neurons = left.slider("Neurons in each hidden layer", 2, 6, 4)
    hidden_activation = left.selectbox("Hidden activation function", ["relu", "sigmoid", "tanh"])
    output_activation = left.selectbox("Output activation function", ["softmax", "linear"])
    weight_seed = left.number_input("Weight seed", 0, 999, 7)

    right.write("**Input values**")
    defaults = [1.0, 0.5, -1.0, 0.25, 0.75, -0.5]
    input_columns = right.columns(2)
    input_values = [input_columns[index % 2].number_input(
        f"input {index + 1}", value=defaults[index], step=0.1, format="%.2f") for index in range(number_of_inputs)]
    right.caption("Softmax gives one probability per class (3 classes here); linear gives a single number.")

    layer_sizes = [number_of_inputs] + [neurons] * hidden_layers + ([3] if output_activation == "softmax" else [1])
    parameters = network.initialize_parameters(layer_sizes, seed=int(weight_seed))
    inputs = np.array([input_values])
    cache = network.forward_pass(parameters, inputs, hidden_activation, output_activation)

    st.divider()
    st.subheader("What each layer produced")
    st.write(f"Layer sizes: {layer_sizes}")
    for layer in range(1, len(layer_sizes)):
        is_output = layer == len(layer_sizes) - 1
        activation_name = output_activation if is_output else hidden_activation
        with st.expander(f"Layer {layer}: {layer_sizes[layer]} neurons, activation {activation_name}"):
            z_column, a_column = st.columns(2)
            names = [f"neuron {i + 1}" for i in range(layer_sizes[layer])]
            z_column.write("**z** before the activation")
            z_column.dataframe({"neuron": names, "z": cache["pre_activations"][layer - 1][0]},
                               hide_index=True, width="stretch")
            a_column.write(f"**a = {activation_name}(z)**")
            a_column.dataframe({"neuron": names, "a": cache["activations"][layer][0]},
                               hide_index=True, width="stretch")

    st.write("**The first neuron of the first hidden layer, with the actual numbers:**")
    products = [f"({w:.3f} \\times {x:.2f})" for w, x in zip(parameters["W1"][:, 0], inputs[0])]
    z_first = cache["pre_activations"][0][0, 0]
    st.latex("z_1 = " + " + ".join(products) + f" + ({parameters['b1'][0]:.3f}) = {z_first:.4f}")
    st.write(f"then {hidden_activation}({z_first:.4f}) = {cache['activations'][1][0, 0]:.4f}, "
             "which is one input of the next layer.")
    st.pyplot(plot_curves(
        {f"layer {layer}": (np.arange(1, layer_sizes[layer] + 1), cache["activations"][layer][0])
         for layer in range(1, len(layer_sizes))}, "Activation value of each neuron", "activation value",
        "neuron number"))


# ---------------------------------------------------------------------------
# Section 2: loss, backpropagation, weight update
# ---------------------------------------------------------------------------


@st.cache_data
def gradient_check_result():
    data = load_data()
    return backprop.gradient_check(
        network.initialize_parameters([4, 5, 5, 10], seed=3),
        dataset.prepare_features(data["training_raw"][:8, :4]), data["training_labels"][:8],
        penalty_type="l2", penalty_strength=0.1)


@st.cache_data
def example_loss(index):
    """The loss of one example, and the cost over the whole training set."""
    data = load_data()
    inputs = dataset.prepare_features(data["training_raw"])
    labels = data["training_labels"]
    trained, _ = training.train_network(network.initialize_parameters([64, 32, 32, 10], seed=0),
                                        inputs, labels, inputs, labels,
                                        number_of_iterations=200, learning_rate=0.1)
    probabilities = network.forward_pass(trained, inputs, "relu", "softmax")["activations"][-1]
    losses = -np.log(probabilities[np.arange(len(labels)), labels] + 1e-12)
    return dict(probabilities=probabilities[index], true_label=int(labels[index]),
                loss=float(losses[index]), cost=float(np.mean(losses)), count=len(labels))


@st.cache_data
def update_rule_example(learning_rate):
    """One weight, its gradient, and its value after a single update."""
    data = load_data()
    parameters = network.initialize_parameters([64, 32, 32, 10], seed=0)
    _, gradients, _ = backprop.compute_cost_and_gradients(
        parameters, dataset.prepare_features(data["training_raw"]),
        training.one_hot(data["training_labels"], 10))
    updated = backprop.update_parameters(parameters, gradients, learning_rate)
    return float(parameters["W1"][0, 0]), float(gradients["dW1"][0, 0]), float(updated["W1"][0, 0])


@st.cache_data
def learning_rate_comparison(rates, iterations):
    data = load_data()
    inputs = dataset.prepare_features(data["training_raw"])
    validation_inputs = dataset.prepare_features(data["validation_raw"])
    curves, summary = {}, {}
    for rate in rates:
        _, history = training.train_network(
            network.initialize_parameters([64, 32, 32, 10], seed=0), inputs, data["training_labels"],
            validation_inputs, data["validation_labels"], number_of_iterations=iterations,
            learning_rate=rate, seed=0, record_every=max(1, iterations // 60))
        curves[rate] = history
        summary[rate] = {"final training cost": history["train_cost"][-1],
                         "final validation cost": history["validation_cost"][-1],
                         "training error (%)": history["train_error"][-1],
                         "validation error (%)": history["validation_error"][-1]}
    return curves, summary


def section_two():
    st.header("2. Loss, backpropagation and weight update")
    st.write("The loss belongs to one example; the cost is the average loss over the dataset. Backpropagation "
             "gives the derivative of the cost for every weight, and the update rule takes a step against it.")

    st.subheader("Loss for one example, and the cost over the dataset")
    demo = example_loss(st.slider("Pick an example from the training set", 0, 200, 0))
    left, right = st.columns(2)
    left.write(f"True class: **{demo['true_label']}**")
    left.dataframe({"class": [str(d) for d in range(10)], "predicted probability": demo["probabilities"]},
                   hide_index=True, width="stretch")
    right.latex(f"\\text{{loss}} = -\\log({demo['probabilities'][demo['true_label']]:.4f}) = {demo['loss']:.4f}")
    right.latex(f"\\text{{cost}} = \\frac{{1}}{{m}}\\sum \\text{{loss}}_i = {demo['cost']:.4f}")
    right.caption(f"The cost is that loss averaged over all {demo['count']} training examples.")

    st.divider()
    st.subheader("Gradient check: backpropagation against the numerical gradient")
    st.write("The numerical gradient nudges one weight by 1e-5, runs the forward pass twice and measures the "
             "change: slow, but independent of the backpropagation code. Small network (4-5-5-10), 8 real "
             "examples, L2 penalty on.")
    result = gradient_check_result()
    st.metric("Largest relative error", f"{result['largest_relative_error']:.2e}")
    st.dataframe({"parameter": list(result["errors_per_parameter"]),
                  "largest relative error": [f"{v:.2e}" for v in result["errors_per_parameter"].values()]},
                 hide_index=True, width="stretch")
    st.caption(f"{result['number_of_parameters_checked']} parameters checked. Around 1e-9 is rounding error: "
               "the two methods agree.")

    st.divider()
    st.subheader("The update rule")
    st.latex("w \\leftarrow w - \\alpha \\frac{\\partial C}{\\partial w}")
    before, gradient, after = update_rule_example(
        st.select_slider("Learning rate for this example", [0.001, 0.01, 0.1, 0.5], 0.1))
    st.write(f"First weight of the first layer, w = {before:.6f}, gradient dC/dw = {gradient:.6f}:")
    st.latex(f"w \\leftarrow {before:.6f} - \\alpha \\times ({gradient:.6f}) = {after:.6f}")

    st.divider()
    st.subheader("Cost against iterations, for different learning rates")
    rates = st.multiselect("Learning rates to compare (at least three)",
                           [0.001, 0.01, 0.05, 0.1, 0.3, 0.5], default=[0.001, 0.01, 0.1, 0.5])
    iterations = st.slider("Iterations", 50, 600, 300, step=50)
    if len(rates) < 3:
        st.warning("Choose at least three learning rates to make the comparison.")
        return
    curves, summary = learning_rate_comparison(tuple(rates), iterations)
    st.pyplot(plot_curves({f"learning rate {rate}": (curves[rate]["iteration"], curves[rate]["train_cost"])
                           for rate in rates}, "Training cost against iterations", "cost"))
    st.dataframe({"learning rate": list(summary),
                  **{key: [round(row[key], 4) for row in summary.values()] for key in next(iter(summary.values()))}},
                 hide_index=True, width="stretch")
    st.caption("Every run starts from the same weights and sees the same data, so only the learning rate "
               "differs. Too small and the cost barely moves; too large and the curve jumps.")


# ---------------------------------------------------------------------------
# Section 3: regularization
# ---------------------------------------------------------------------------


@st.cache_data
def small_training_set(number_of_examples, label_noise_percent):
    """A deliberately small training set, optionally with some wrong labels.

    A small set is what makes memorizing possible in a few seconds. The wrong
    labels are applied to the training set only: the validation set is untouched.
    """
    data = load_data()
    small_raw, small_labels = dataset.take_subset(data["training_raw"], data["training_labels"],
                                                  number_of_examples, seed=1)
    small_labels = small_labels.copy()
    if label_noise_percent > 0:
        rng = np.random.default_rng(7)
        count = int(round(label_noise_percent / 100.0 * len(small_labels)))
        indices = rng.choice(len(small_labels), count, replace=False)
        small_labels[indices] = (small_labels[indices] + rng.integers(1, 10, count)) % 10
    return small_raw, small_labels


@st.cache_data
def regularization_experiment(number_of_examples, noise, penalty_type, strength, dropout, iterations, rate):
    data = load_data()
    small_raw, small_labels = small_training_set(number_of_examples, noise)
    inputs = dataset.prepare_features(small_raw)
    validation_inputs = dataset.prepare_features(data["validation_raw"])
    validation_labels = data["validation_labels"]

    def run(penalty, penalty_strength, dropout_rate):
        trained, history = training.train_network(
            network.initialize_parameters([64, 128, 128, 10], seed=0), inputs, small_labels,
            validation_inputs, validation_labels, number_of_iterations=iterations, learning_rate=rate,
            penalty_type=penalty, penalty_strength=penalty_strength, dropout_rate=dropout_rate,
            seed=0, record_every=max(1, iterations // 80))
        summary = {"final training error (%)": history["train_error"][-1],
                   "final validation error (%)": history["validation_error"][-1],
                   "best validation error (%)": min(history["validation_error"]),
                   "final validation cost": history["validation_cost"][-1],
                   "sum of squared weights": float(sum(np.sum(trained[n] ** 2)
                                                       for n in trained if n.startswith("W")))}
        return history, summary

    regularized, regularized_summary = run(penalty_type, strength, dropout)
    plain, plain_summary = run("none", 0.0, 0.0)
    return dict(regularized=(regularized, regularized_summary), unregularized=(plain, plain_summary),
                size=len(small_labels), noisy=int(round(noise / 100.0 * len(small_labels))))


def section_three():
    st.header("3. Regularization")
    st.write("The network is deliberately given more power than the data deserves: two hidden layers of 128 "
             "neurons and a small training set. It can memorize the examples, so the training error keeps "
             "falling while the validation error stops falling and rises. Then an L1 or L2 penalty, or "
             "dropout, is added and both are plotted together.")

    columns = st.columns(3)
    number_of_examples = columns[0].slider("Training examples", 50, 400, 200, step=50)
    noise = columns[0].slider(
        "Wrong labels in the training set (%)", 0, 20, 10, step=5,
        help="Real datasets contain mistakes. A few wrong labels give the network something to memorize, "
             "which makes overfitting visible in seconds. The validation set is untouched.")
    penalty_type = columns[1].selectbox("Penalty", ["none", "l2", "l1"], index=1)
    strength = columns[1].select_slider(
        "Penalty strength (lambda)", [0.0, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0], 0.1,
        help="L2 adds lambda/(2m) * sum(W^2) to the cost; L1 adds lambda/m * sum(|W|).")
    dropout = columns[2].slider("Dropout rate", 0.0, 0.7, 0.0, step=0.1)
    iterations = columns[2].slider("Iterations", 200, 1500, 800, step=100)
    rate = columns[2].select_slider("Learning rate", [0.01, 0.05, 0.1, 0.3, 0.5], 0.3)

    results = regularization_experiment(number_of_examples, noise, penalty_type, strength, dropout,
                                        iterations, rate)
    regularized, regularized_summary = results["regularized"]
    plain, plain_summary = results["unregularized"]
    st.caption(f"{results['size']} training examples, {results['noisy']} with a wrong label. Validation "
               "untouched. Network 64-128-128-10.")

    st.subheader("Error against iterations")
    st.pyplot(plot_curves({
        "training error (unregularized)": (plain["iteration"], plain["train_error"]),
        "validation error (unregularized)": (plain["iteration"], plain["validation_error"]),
        "training error (regularized)": (regularized["iteration"], regularized["train_error"]),
        "validation error (regularized)": (regularized["iteration"], regularized["validation_error"]),
    }, "Training and validation error", "error (%)"))
    st.subheader("Cost against iterations")
    st.pyplot(plot_curves({
        "training cost (unregularized)": (plain["iteration"], plain["train_cost"]),
        "validation cost (unregularized)": (plain["iteration"], plain["validation_cost"]),
        "training cost (regularized)": (regularized["iteration"], regularized["train_cost"]),
        "validation cost (regularized)": (regularized["iteration"], regularized["validation_cost"]),
    }, "Training and validation cost", "cost"))

    st.subheader("The two models side by side")
    st.dataframe({"measurement": list(plain_summary),
                  "unregularized": [round(v, 4) for v in plain_summary.values()],
                  "with regularization": [round(v, 4) for v in regularized_summary.values()]},
                 hide_index=True, width="stretch")
    st.info("Gap between training and validation error at the end, unregularized: "
            f"{plain_summary['final validation error (%)'] - plain_summary['final training error (%)']:.2f} "
            "percentage points. The training error keeps falling while the validation error does not follow "
            "it down: the network is memorizing, including the wrong labels.")


# ---------------------------------------------------------------------------
# Section 4: classification task
# ---------------------------------------------------------------------------


@st.cache_resource
def trained_classifier(hidden_size, learning_rate, batch_size, patience):
    """Train, save, reload, and check that the reloaded model predicts the same."""
    data = load_data()
    model, history, summary = classifier.train_classifier(
        data["training_raw"], data["training_labels"], data["validation_raw"], data["validation_labels"],
        hidden_size=hidden_size, learning_rate=learning_rate, batch_size=batch_size, patience=patience, seed=0)
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    classifier.save_model(model, MODEL_FILE, hidden_size=hidden_size, seed=0)
    reloaded, checkpoint = classifier.load_model(MODEL_FILE)
    in_memory = classifier.predict_labels(model, data["test_raw"])
    return dict(model=reloaded, history=history, summary=summary,
                test_accuracy=float(100.0 * np.mean(in_memory == data["test_labels"])),
                training_accuracy=classifier.accuracy(model, data["training_raw"], data["training_labels"]),
                validation_accuracy=classifier.accuracy(model, data["validation_raw"], data["validation_labels"]),
                confusion_matrix=classifier.confusion_matrix(data["test_labels"], in_memory),
                reload_identical=bool(np.array_equal(in_memory, classifier.predict_labels(reloaded, data["test_raw"]))),
                pixel_scale=checkpoint["pixel_scale"], test_size=len(data["test_labels"]))


def section_four():
    st.header("4. Classification task")
    st.write("1797 small 8x8 images of handwritten digits, split 60% training / 20% validation / 20% test. "
             "The classifier is a PyTorch network: 64 inputs, two hidden layers of 64 with ReLU, 10 outputs, "
             "cross-entropy loss. Early stopping watches the validation loss and keeps the weights of the best "
             "epoch. The test set is used once, at the end.")

    columns = st.columns(4)
    hidden_size = columns[0].select_slider("Hidden layer size", [16, 32, 64, 128], 64)
    learning_rate = columns[1].select_slider("Learning rate", [0.0005, 0.001, 0.005, 0.01], 0.01)
    batch_size = columns[2].select_slider("Batch size", [16, 32, 64], 32)
    patience = columns[3].slider("Early stopping patience (epochs)", 3, 40, 20)

    result = trained_classifier(hidden_size, learning_rate, batch_size, patience)
    history, summary = result["history"], result["summary"]

    st.subheader("Training history")
    st.pyplot(plot_curves({"training loss": (history["epoch"], history["training_loss"]),
                           "validation loss": (history["epoch"], history["validation_loss"])},
                          "Loss per epoch", "cross-entropy loss", "epoch"))
    st.write(f"Best validation loss at epoch **{summary['best_epoch']}**; training ran "
             f"**{summary['epochs_run']}** epochs and "
             + ("stopped early" if summary["stopped_early"] else "reached the limit")
             + f" with patience {summary['patience']}. The weights of epoch {summary['best_epoch']} were kept.")

    st.subheader("Results on the test set")
    metrics = st.columns(4)
    metrics[0].metric("Test accuracy", f"{result['test_accuracy']:.2f}%")
    metrics[1].metric("Validation accuracy", f"{result['validation_accuracy']:.2f}%")
    metrics[2].metric("Training accuracy", f"{result['training_accuracy']:.2f}%")
    metrics[3].metric("Test examples", result["test_size"])
    st.write("**Confusion matrix on the test set** (rows = true class, columns = predicted class)")
    st.dataframe(result["confusion_matrix"], width="stretch")
    st.caption(f"{int(np.trace(result['confusion_matrix']))} of "
               f"{int(result['confusion_matrix'].sum())} test examples are on the diagonal.")

    st.subheader("Run a prediction")
    data = load_data()
    index = st.slider("Pick an example from the test set", 0, result["test_size"] - 1, 0)
    raw_example = data["test_raw"][index:index + 1]
    probabilities = classifier.predict_probabilities(result["model"], raw_example)[0]
    predicted, true_label = int(np.argmax(probabilities)), int(data["test_labels"][index])

    image_column, table_column = st.columns([1, 2])
    figure, axes = plt.subplots(figsize=(2.4, 2.4))
    axes.imshow(dataset.image_from_pixels(raw_example[0]), cmap="gray_r")
    axes.set_title(f"true class: {true_label}")
    axes.axis("off")
    image_column.pyplot(figure)
    table_column.write(f"Prediction: **{predicted}** ({'correct' if predicted == true_label else 'wrong'}), "
                       f"probability {probabilities[predicted]:.4f}")
    table_column.dataframe({"class": [str(d) for d in range(10)], "probability": probabilities},
                           hide_index=True, width="stretch")

    st.subheader("The saved model loads and predicts the same way")
    st.write("The model is saved to `models/digits_classifier.pt` with its architecture and its preprocessing "
             "constant. The predictions above come from the **reloaded** model, and they were compared with the "
             f"model in memory: identical = **{result['reload_identical']}**, pixel scale in the checkpoint = "
             f"**{result['pixel_scale']}**, and both paths use `dataset.prepare_features()`.")


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

SECTIONS = {"1. Forward propagation": section_one,
            "2. Loss, backpropagation and weight update": section_two,
            "3. Regularization": section_three,
            "4. Classification task": section_four}

st.title("Neural Networks project")
st.write("Four sections, in the order of the lectures. Sections 1 to 3 are written by hand in NumPy; "
         "section 4 uses PyTorch.")

with st.sidebar:
    st.header("Sections")
    requested = st.query_params.get("section", "1")
    choice = st.radio("Go to", list(SECTIONS),
                      index=int(requested) - 1 if requested in {"1", "2", "3", "4"} else 0)
    st.divider()
    st.caption("Computed live from the code in this folder, with fixed seeds. "
               "Dataset: the handwritten digits in data/digits.csv.")

SECTIONS[choice]()
