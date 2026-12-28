# Neural Networks project

An interactive application that shows a neural network from the first multiply-add to a trained
classifier. It follows the four sections of the project description, in order:

| Section | What it shows |
| --- | --- |
| 1. Forward propagation | You choose the number of inputs, the number of hidden layers (2 or 3), the activation functions and the input values; the app shows every layer's z and a values, and writes out the arithmetic of the first neuron with the real numbers. |
| 2. Loss, backpropagation, weight update | The loss of one example and the cost over the whole dataset, a gradient check of backpropagation against the numerical gradient, the update rule shown on one real weight, and four learning rates plotted against iterations. |
| 3. Regularization | An honest overfitting case, an L1 or L2 penalty with a strength control, dropout, and a side-by-side comparison with the unregularized model. |
| 4. Classification task | A PyTorch classifier on real data, split into training / validation / test, early stopping on the validation loss, test accuracy, a confusion matrix, and a live prediction. |

Sections 1 to 3 are written by hand in NumPy, so the forward pass, the backpropagation and the
gradient check are the project's own code. Section 4 uses PyTorch, which the assignment allows.

---

## 1. Setup on Windows, step by step

This section assumes you have never run a Python project before. Follow it in order and do not skip
a step. Every command is typed into a black window called **Command Prompt**.

### Step 1: extract the project

1. Right-click the zip file and choose **Extract All...**
2. Extract it to `C:\nn_project` (a short path with no spaces is easiest).
3. Open that folder. You should see `app.py`, `README.md`, `requirements.txt`, and folders called
   `data`, `models`, `results`, `scripts`.

> Keep the project out of OneDrive, Desktop and Documents if you can. OneDrive sometimes locks files
> while syncing, which shows up later as a strange permission error.

### Step 2: install Python

1. Go to <https://www.python.org/downloads/> and download **Python 3.12** (64-bit).
2. Run the installer.
3. **On the first screen, tick the box "Add python.exe to PATH"** at the bottom. This is the single
   most important click in the whole setup.
4. Click **Install Now** and wait for it to finish, then close the installer.

To check it worked, press `Windows key + R`, type `cmd`, press Enter, and in the black window type:

```
python --version
```

You should see `Python 3.12.x`. If you see an error instead, go to the first row of the error table
further down.

### Step 3: open Command Prompt inside the project folder

1. Open `C:\nn_project` in File Explorer.
2. Click once on the address bar at the top (where the folder path is written).
3. Type `cmd` and press Enter.

A black window opens, already pointing at the project folder. The line before the blinking cursor
should end with `C:\nn_project>`.

### Step 4: create a virtual environment

A virtual environment is a private folder that holds this project's packages, so they cannot clash
with anything else on the computer.

```
python -m venv .venv
```

Nothing is printed. It takes a few seconds. A new folder `.venv` appears in the project.

### Step 5: activate the virtual environment

```
.venv\Scripts\activate
```

The prompt now starts with `(.venv)`. That is how you know it worked. **Every command below must be
run in a window that shows `(.venv)`.**

If you close the window, the environment is deactivated. To come back later: open Command Prompt in
the project folder again and run `.venv\Scripts\activate` again.

### Step 6: install the dependencies

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

This downloads NumPy, Matplotlib, Streamlit and PyTorch. It takes a few minutes and needs an internet
connection. When it finishes you should see `Successfully installed ...`.

The default PyTorch on Windows is already the CPU version, so nothing else is needed there. On Linux
the default PyTorch download includes a large CUDA package; to avoid it, run
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu` first.

### Step 7: run the application

```
python -m streamlit run app.py
```

Two things happen: the window prints a local address, and your browser opens on the app. If the
browser does not open by itself, type this into it:

```
http://localhost:8501
```

The four sections are in the left sidebar. The first page takes a few seconds the very first time,
because PyTorch has to load.

### Step 8: stop the application

Click the Command Prompt window and press `Ctrl + C`. The app stops and the address stops working.

### Step 9: run it again another day

Open Command Prompt in `C:\nn_project`, then:

```
.venv\Scripts\activate
python -m streamlit run app.py
```

You do not need to install anything again.

---

## 2. Common errors and their fixes

| What you see | What it means | The fix |
| --- | --- | --- |
| `'python' is not recognized as an internal or external command` | Python is installed but not on the PATH. | Reinstall Python and tick "Add python.exe to PATH" on the first screen. As a quick test, try `py --version` instead of `python --version`; if that works, use `py` everywhere below. |
| `'streamlit' is not recognized as an internal or external command` | The `streamlit` shortcut is not on the PATH. | Do not call `streamlit` directly. Use `python -m streamlit run app.py`. |
| `ModuleNotFoundError: No module named 'streamlit'` (or `numpy`, `torch`) | The virtual environment is not active, or the packages went into a different Python. | Check the prompt shows `(.venv)`. If not, run `.venv\Scripts\activate`. Then `python -m pip install -r requirements.txt` again. |
| `.venv\Scripts\activate : File ... cannot be loaded because running scripts is disabled on this system` | Windows PowerShell is blocking the activation script. | Easiest: use **Command Prompt** (`cmd`), not PowerShell. If you must use PowerShell: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and then activate again. |
| `FileNotFoundError: ... data/digits.csv` | The app was started from the wrong folder, or the `data` folder was not extracted. | Run `cd` in the window: the prompt must show `C:\nn_project>`. Check that `data\digits.csv` exists in File Explorer. |
| `Port 8501 is already in use` | An older copy of the app is still running. | Close the other Command Prompt window, or run `python -m streamlit run app.py --server.port 8502` and open `http://localhost:8502`. |
| The browser opens but the page stays blank or says "Please wait" | The page is still loading, or the address is wrong. | Wait a few seconds. Check the address is `http://localhost:8501`. Look at the Command Prompt window: if it shows an error, that error is the real problem. |
| `Permission denied` or `Access is denied` while installing or running | The folder is inside OneDrive, or in `C:\Program Files`. | Move the project to `C:\nn_project` and start again from Step 3. |
| `ERROR: Could not build wheels for ...` | The Python version is too new for one of the packages. | Install Python 3.12 (64-bit) and recreate the virtual environment. |
| Installation stops with a network error | The download was interrupted. | Run `python -m pip install -r requirements.txt` again. It continues from where it stopped. |
| The app runs but the page is very slow the first time | PyTorch is being imported and the first training run is happening. | This is normal. Later loads reuse cached results. |
| `UnicodeDecodeError` when opening the CSV in Excel | Excel is guessing the wrong encoding. | Do not open the CSV in Excel. The app reads it correctly with NumPy. |

If something else happens, read the last five lines in the Command Prompt window. Python prints the
file name and the line number of the real problem there.

---

## 3. Setup on macOS or Linux

```bash
cd ~/nn_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On a Linux machine without an NVIDIA GPU, install PyTorch without the CUDA packages first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Stop with `Ctrl + C`.

---

## 4. Running the checks

```bash
python scripts/run_all_checks.py
```

This trains everything, verifies every requirement that can be verified, prints one PASS/FAIL line
per check with the real numbers, and writes `results/report.json`. It takes about 7 seconds on one
CPU core. Exit code 0 means every check passed. It is the script that produced the numbers in
section 6 of this README.

---

## 5. The dataset, and where it lives

The dataset is already in the zip: `data/digits.csv`. Nothing has to be downloaded, and the app
works without an internet connection.

* 1797 examples, each an 8x8 greyscale image of a handwritten digit
* 64 pixel values per example, from 0 to 16, plus the label (0 to 9)
* 260 KB, one row per example: `label`, then `pixel_0` to `pixel_63`
* Source: the UCI "Optical Recognition of Handwritten Digits" dataset (Alpaydin and Kaynak,
  Bogazici University), the same copy that ships with scikit-learn. Public research data, freely
  redistributable. See `data/README.md`.

The split is fixed: 60% training (1078 examples), 20% validation (359), 20% test (360), stratified by
class, seed 42. The only preprocessing is dividing the pixels by 16 to put them in the range 0 to 1,
and it happens in one function, `dataset.prepare_features`, which both training and prediction call.

If the file is ever missing, the app stops with a `FileNotFoundError` naming the path; put the CSV
back at `data/digits.csv`.

---

## 6. Results from real runs

These numbers come from `python scripts/run_all_checks.py` on this machine. All 14 checks passed.

**Forward pass.** A hand calculation of the same network agrees with the code exactly (difference
0.0), and the softmax output sums to 1.000000000000.

**Gradient check.** Largest relative error between backpropagation and the numerical gradient:

| Configuration | Parameters checked | Largest relative error |
| --- | --- | --- |
| ReLU hidden, softmax + cross-entropy, L2 penalty | 115 | 3.9e-08 |
| tanh hidden, linear output + MSE, L1 penalty | 61 | 1.2e-09 |
| sigmoid hidden, softmax + cross-entropy, no penalty | 142 | 2.8e-09 |

**Learning rates.** Same starting weights, same data, 300 full-batch iterations, 64-32-32-10 network:

| Learning rate | Final training cost | Training error | Validation error |
| --- | --- | --- | --- |
| 0.001 | 2.317 | 89.6% | 88.3% |
| 0.01 | 1.836 | 51.0% | 48.2% |
| 0.1 | 0.151 | 3.3% | 4.7% |
| 0.5 | 0.023 | 0.5% | 2.2% |

**Overfitting (section 3).** 200 training examples, 20 of them with a deliberately wrong label,
network 64-128-128-10, 800 iterations at learning rate 0.3:

* training error falls from 90.5% to 0.0%
* validation error falls to a best of 7.8% at iteration 80, then rises to 14.5% by iteration 800

**Regularization.** Same setup, at the end of training:

| Model | Training error | Validation error | Sum of squared weights |
| --- | --- | --- | --- |
| unregularized | 0.0% | 14.5% | 689.0 |
| L2, lambda 0.1 | 0.0% | 13.6% | 569.0 |
| L2, lambda 1.0 | 0.5% | 11.4% | 176.0 |
| L1, lambda 0.1 | 0.5% | 11.7% | 303.0 |
| dropout 0.5 | 0.0% | 9.5% | -- |

**Classification (section 4).** Early stopping stopped at epoch 42; the best validation loss was at
epoch 22 and those weights were kept. Test accuracy 97.50% (351 of 360 correct). The saved model was
reloaded from disk and produced identical predictions on all 360 test examples.

---

## 7. The files

| File | Lines | What it contains |
| --- | --- | --- |
| `app.py` | 438 | The Streamlit application: the four sections and their controls. |
| `network.py` | 130 | Activation functions, weight initialisation, the forward pass, prediction. |
| `backprop.py` | 161 | Losses, penalties, backpropagation, the numerical gradient, the gradient check, the update rule. |
| `training.py` | 64 | The training loop, the error rate. |
| `classifier.py` | 173 | Section 4: the PyTorch model, early stopping, saving, loading, accuracy, confusion matrix. |
| `dataset.py` | 74 | Loading the CSV, scaling the pixels, the train/validation/test split. |
| `scripts/run_all_checks.py` | 204 | Runs every experiment and writes the evidence. |

About 1240 lines in total: roughly 600 for the network and the training code, 440 for the interface,
and 200 for the check script.

---

## 8. Decisions worth knowing

* **Streamlit, not a desktop GUI.** The assignment allows either. Streamlit gives sliders and live
  plots with much less code than Tkinter, so there is less code to explain.
* **NumPy for sections 1 to 3.** The assignment asks the team to implement the forward pass,
  backpropagation and the update rule, so they are not hidden inside a framework.
* **PyTorch for section 4.** The assignment allows a framework there, and PyTorch makes the training
  loop, the validation loop and early stopping explicit.
* **The digits dataset.** 1797 examples of 64 pixels, bundled with the project, trains in seconds,
  and is real data. It is also small enough to overfit on purpose, which section 3 needs.
* **60 / 20 / 20 split.** The assignment does not give proportions. This leaves a validation set big
  enough to trust and a test set of 360.
* **Wrong labels in section 3.** Real datasets contain mistakes, and a few wrong labels are what make
  memorization visible in seconds instead of hours. They are applied to the training set only, the
  validation set is never touched, and the slider goes to 0% if you want the same experiment on clean
  data.
* **Full-batch gradient descent in sections 1 to 3.** The simplest version, no shuffling, and the
  curves are exactly reproducible. Section 4 uses mini-batches, because that is how PyTorch is used.
* **The penalty touches the weights, not the biases.** The usual convention. L2 adds
  `lambda/(2m) * sum(W^2)` to the cost, L1 adds `lambda/m * sum(|W|)`, so the strength does not depend
  on the dataset size. The L2 penalty inside the update rule is weight decay.

---

## 9. Limitations, stated plainly

* The gradient check runs on a small network with a few examples, not on the full 64-32-32-10
  network: the numerical gradient needs two forward passes per parameter, so a full check would take
  minutes. The code path being checked is the same one training uses.
* Sections 1 to 3 use full-batch gradient descent, not stochastic gradient descent, so training is
  slower than a mini-batch version would be on a big dataset.
* On clean data the digits dataset is easy: with 200 clean examples the validation error mostly
  flattens while the validation cost rises. The wrong-label slider is what makes the error rate
  itself rise clearly.
* No convolution, no batch normalisation, no learning-rate schedule, no hyperparameter search: none
  of them is asked for, and each one would be another thing to defend.

---

## 10. Reproducibility

Every random step takes a seed: the dataset split (42), the NumPy weight initialisation (0, or the
slider in section 1), the dropout masks (0), the small training set in section 3 (1), and the PyTorch
initialisation and shuffling (0). Two runs of the app or of the check script give the same numbers.
