# Requirement checklist

The assignment's wording is quoted exactly on the left. On the right is where it is implemented and
how it was checked. Nothing here is a requirement I invented: where the document is silent, the
choice is listed in section G so it can be defended as a choice.

## A. The application

| Assignment wording | Where | Evidence |
| --- | --- | --- |
| "Every team must deliver a working interactive application ... that lets a user see and control what the network is doing." | `app.py`, one Streamlit app with the four sections in the sidebar | Runs with `python -m streamlit run app.py`; every number on screen is computed live from the code |
| "built either as a Streamlit web app or as a desktop GUI" | Streamlit web app | Choice recorded as D1 |
| "The project must be delivered as an application that runs on another person's computer." | `requirements.txt`, `README.md` section 1 (Windows, step by step), dataset bundled in `data/digits.csv` | Install and run commands for Windows, macOS and Linux; no internet needed at run time |

## B. Section 1: forward propagation

| Assignment wording | Where | Evidence |
| --- | --- | --- |
| "Implement a network with at least 2 hidden layers." | `network.py` builds any number of layers; the app offers 2 or 3 and never fewer | Section 1 always runs with 2 or 3 hidden layers |
| "Let the user choose the activation function of the hidden layers (for example ReLU, sigmoid or tanh)" | `network.py` ACTIVATIONS; "Hidden activation function" control | All three selectable; the check script runs the forward pass with tanh and gradient checks with all three |
| "and use a linear or softmax output, depending on the task." | `network.py` softmax and linear; "Output activation function" control switches a 3-class softmax output and a single linear output | Softmax output sums to 1.000000000000 in the checks |
| "The application lets the user choose the number of inputs and the activation function" | Number of inputs 2-6, neurons per hidden layer, both activation controls | Section 1 |
| "enter the input values" | One number field per input | Section 1 |
| "and shows each layer's values." | A table of z and a for every layer, the arithmetic of the first neuron written out with the real numbers, and a chart of the activations | Section 1 |

## C. Section 2: loss, backpropagation and weight update

| Assignment wording | Where | Evidence |
| --- | --- | --- |
| "Implement the loss for one example and the cost over a dataset (for example MSE, or cross-entropy for classification)." | `backprop.py`: `cross_entropy_for_one_example`, `cross_entropy_cost`, `mean_squared_error_cost`; section 2 shows both the loss of one chosen example and the cost over all 1078 training examples | Both shown side by side in the app, with the formula and the numbers |
| "Implement backpropagation and verify it against a numerical gradient check." | `backprop.py`: `backward_pass`, `numerical_gradient` (central difference), `gradient_check` | Largest relative error 3.9e-08 (ReLU/softmax/cross-entropy + L2, 115 parameters), 1.2e-09 (tanh/linear/MSE + L1), 2.8e-09 (sigmoid, no penalty); the threshold in the checks is 1e-06 |
| "Implement the update rule" | `backprop.py`: `update_parameters`, w <- w - learning_rate * dC/dw; the app shows one real weight, its gradient and the value after one update | Section 2, "The update rule" |
| "and compare at least three learning rates." | `training.py` training loop driven from the app; a multi-select of six rates that requires at least three, four by default | 0.001: cost 2.317 / 88.3% validation error; 0.01: 1.836 / 48.2%; 0.1: 0.151 / 4.7%; 0.5: 0.023 / 2.2% |
| "The application plots the cost against iterations" | One line per learning rate, cost against iterations | Section 2 |
| "and lets the user change the learning rate." | Learning-rate multi-select, plus a learning-rate selector for the update-rule example | Section 2 |

## D. Section 3: regularization

| Assignment wording | Where | Evidence |
| --- | --- | --- |
| "Show an overfitting case: training error keeps falling while validation error rises." | Section 3: small training set (200 by default), large network (64-128-128-10) | Training error 90.5% -> 0.0%; validation error 90.3% -> best 7.8% -> 14.5% at the end |
| "Add an L1 or L2 penalty and show how different strengths change the result." | `backprop.py` `penalty_cost` and the penalty gradient; penalty selector (none / L2 / L1) and a strength control with eight values | Validation error: unregularized 14.5%, L2 0.1 -> 13.6%, L2 1.0 -> 11.4%, L1 0.1 -> 11.7% |
| "Add dropout (and weight decay if using PyTorch)" | Inverted dropout in `network.py` with its mask in the backward pass; the L2 penalty inside the update rule is weight decay | Dropout 0.5 -> 9.5%; L2 1.0 -> 11.4% with the sum of squared weights down from 689 to 176 |
| "and compare with the unregularized model." | Every run in section 3 also trains the unregularized model from the same starting weights, and both are plotted | Section 3 plots and the side-by-side table |
| "The application has controls for the penalty strength and the dropout rate" | Strength control 0.0 to 2.0, dropout control 0.0 to 0.7 | Section 3 |
| "and shows the training and validation curves." | Error against iterations and cost against iterations, each with training and validation, for the regularized and the unregularized model | Section 3 |

## E. Section 4: classification task

| Assignment wording | Where | Evidence |
| --- | --- | --- |
| "Choose a classification dataset" | `data/digits.csv`: 1797 examples of 8x8 handwritten digits, 10 classes, bundled, source and licence in `data/README.md` | Choice recorded as D3 |
| "and split it into training, validation and test sets." | `dataset.split_train_validation_test`, stratified, seed 42 | 1078 / 359 / 360 |
| "Build and train a classifier with Keras, PyTorch or any other method the team prefers." | `classifier.py`: PyTorch, 64 -> 64 -> 64 -> 10, ReLU, cross-entropy, Adam | Training takes about 1.5 seconds |
| "Use a validation set and early stopping" | `train_classifier` measures the validation loss every epoch, stops after 20 epochs without improvement, restores the best weights | Best validation loss at epoch 22, stopped at epoch 42 |
| "and report accuracy and a confusion matrix on the test set." | `accuracy` and `confusion_matrix` in `classifier.py`, shown in the app and in `results/report.json` | Test accuracy 97.50% (351 of 360), full 10x10 confusion matrix |
| "The application lets the user run a prediction" | "Run a prediction": any test example, the image, the true class, the predicted class, all ten probabilities | Section 4 |
| "and see the training history." | Loss per epoch for training and validation, plus the epoch where early stopping kept the weights | Section 4 |

## F. Learning objectives stated in the document

| Objective | Where it is met |
| --- | --- |
| "Compute a forward pass by hand and in code" | Section 1 prints the multiply-add for the first neuron with the real numbers; the check script recomputes a whole layer by hand and compares it with the code (difference 0.0) |
| "Explain and implement loss, cost, backpropagation and the weight update rule" | `backprop.py`, and the gradient check that proves the derivatives are right |
| "Recognize overfitting and reduce it with L1/L2 penalties, weight decay and dropout" | Section 3 |
| "Build, train and validate a classifier, and use early stopping" | Section 4 |
| "Present the work in an interactive application that other people can run" | The Streamlit app, with the Windows setup section in the README |

## G. Decisions where the document is silent

| # | Decision | Why |
| --- | --- | --- |
| D1 | Streamlit web app rather than a desktop GUI | The document allows either. Streamlit gives sliders and live plots with far less code than Tkinter, so there is less code to defend. |
| D2 | Sections 1 to 3 in plain NumPy, section 4 in PyTorch | The document asks the team to implement the forward pass, backpropagation and the update rule, so they must not be hidden inside a framework. Section 4 explicitly allows a framework. |
| D3 | The handwritten-digits dataset, bundled as a CSV | 1797 examples of 64 pixels trains in seconds on a laptop, needs no internet, and is real data. It is small enough to overfit on purpose, which section 3 needs. |
| D4 | 60 / 20 / 20 split, stratified, seed 42 | The document gives no proportions. This leaves a validation set of 359, big enough to trust, and a test set of 360. |
| D5 | Network sizes: 64-32-32-10 in section 2, 64-128-128-10 in section 3, 64-64-64-10 in section 4 | The document gives no sizes. Section 2 needs speed, section 3 needs enough capacity to overfit 200 examples, section 4 mirrors the hand-written shape so the two can be compared. |
| D6 | A "wrong labels in the training set" control in section 3, 10% by default | Real datasets contain mistakes, and a few wrong labels make memorization visible in seconds. The validation set is never touched and the control goes to 0%. On clean digits the validation *cost* rises clearly but the validation *error rate* mostly flattens. |
| D7 | Full-batch gradient descent in sections 1 to 3 | The simplest form of the update rule, no shuffling, and the curves are exactly reproducible. Section 4 uses mini-batches because that is how PyTorch is normally used. |
| D8 | The penalty touches the weights only, not the biases | The usual convention, stated next to the control. L2 adds `lambda/(2m) * sum(W^2)`, L1 adds `lambda/m * sum(|W|)`, so the strength does not depend on the dataset size. |
| D9 | Accuracy and a 10x10 confusion matrix, no precision/recall table | The document asks for accuracy and a confusion matrix. Precision, recall and F1 are not asked for, so they are not added. |
| D10 | The app also saves the model to `models/digits_classifier.pt` and reloads it | Not required, but it proves the saved model predicts through the same preprocessing. It is a few lines, not a feature. |

## H. Ambiguities, and things not satisfied exactly

1. **"Add dropout (and weight decay if using PyTorch)"** assumes PyTorch is used in section 3. Section 3
   here is NumPy, so there is no PyTorch `weight_decay` argument to switch on. Weight decay is the L2
   penalty inside the update rule, and the numbers show it working: with L2 strength 1.0 the sum of
   squared weights falls from 689 to 176. If the examiner wants the PyTorch argument used literally,
   section 4 is the PyTorch part and adding `weight_decay` there is a one-line change.
2. **"at least 2 hidden layers"** is read as "2 or more". The app offers 2 or 3, so a user cannot
   break the requirement.
3. **"a linear or softmax output, depending on the task"** leaves the output size open. A softmax
   output has 3 classes and a linear output a single number, so the difference is visible.
4. **"training error keeps falling while validation error rises"** holds on the default settings of
   section 3. On a *clean* small training set the training error still falls to 0% and the validation
   cost rises, but the validation error rate only flattens. Both settings are reachable in the app,
   and the difference is stated here and in the README rather than hidden.
5. **The document asks for no written report, notebook or video.** None was produced. What exists is
   the application, the code, the check script and this checklist.
6. **Teams of 3 to 4 students, discussion in the lab session.** Nothing to submit for that, so
   nothing here addresses it.

## I. Deliberately not included

No extra models, no second dataset, no convolution, no batch normalisation, no learning-rate
schedule, no hyperparameter search, no accounts, no database. Each of those would be extra scope with
no requirement behind it, and one more thing to defend.
