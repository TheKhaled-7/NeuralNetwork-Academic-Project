# The dataset

`digits.csv` contains the handwritten-digits dataset, also known as the UCI "Optical Recognition
of Handwritten Digits" dataset.

* 1797 examples
* 64 features per example: an 8x8 greyscale image, flattened, values 0 to 16
* 10 classes: the digits 0 to 9
* First column: `label`. Then `pixel_0` to `pixel_63`, row by row from the top-left corner of the image.

## Where it comes from

The dataset was collected by E. Alpaydin and C. Kaynak (Bogazici University) and donated to the UCI
Machine Learning Repository:

* UCI page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
* Reference: Alpaydin, E. and Kaynak, C. (1998). Cascading classifiers. *Kybernetika*, 34(4), 369-374.

It is also distributed with scikit-learn, which is where this copy was exported from
(`sklearn.datasets.load_digits`). It is a public research dataset, freely redistributable, and it is
small (260 KB) so the project needs no download at run time.

## How the project uses it

* Pixels are divided by 16 to put them in the range 0 to 1 (`dataset.prepare_features`).
* The split is 60% training / 20% validation / 20% test, stratified by class, seed 42
  (`dataset.split_train_validation_test`). That gives 1078, 359 and 360 examples.
* Section 3 additionally takes a small subset of the training set, and optionally gives some of its
  labels a wrong value, so that overfitting can be shown in a few seconds.

To use a different dataset, replace this CSV with the same layout and update the constants in
`dataset.py`.
