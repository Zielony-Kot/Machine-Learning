# Subscription Classification — Naive Bayes & Decision Tree

A machine learning student project focused on predicting whether a customer will purchase a subscription based on demographic and residential characteristics.

The classification problem was implemented and evaluated in two environments:

* **GNU Octave** — Naive Bayes classifier implemented manually
* **Python / PyCharm** — Naive Bayes and Decision Tree classifiers

The project uses categorical customer data and compares the performance of the implemented models using standard classification metrics.

## Project Objective

The goal of the project is to predict whether a new customer will subscribe to a service:

```text
Subscribes = 1 → customer subscribes
Subscribes = 0 → customer does not subscribe
```

The prediction is based on four categorical features: Age, Sex, Income, Residence.
The project also demonstrates how the same classification problem can be implemented in different programming environments.

## Dataset

The project uses customer data from the `DANE` worksheet of the original exercise materials.

Two versions of the dataset are used:

```text
daneSubscribes.xlsx
```

for Python and:

```text
daneSubscribesDlaOctave.csv
```

for GNU Octave.

## Machine Learning Models

The project uses two classification algorithms.

### 1. Naive Bayes

The model was implemented in two environments:

* manually in GNU Octave,
* using `CategoricalNB` in Python.

### 2. Decision Tree

A `DecisionTreeClassifier` was implemented in Python.

The tree was configured with:

```python
max_depth = 4
```

## Technologies

### GNU Octave

### Python

* **Python**
* **PyCharm**
* **pandas**
* **NumPy**
* **scikit-learn**
* **matplotlib**

## Running the Python Version

1. Clone the repository. 

2. Open the project in PyCharm.

3. Install the required Python packages:

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
```

4. Make sure the dataset `daneSubscribes.xlsx` is available in the expected project directory.

5. Run the Python scripts.

## Running the Octave Version

1. Install **GNU Octave**.
2. Open the Octave project.
3. Make sure `daneSubscribesDlaOctave.csv` is available.
4. Run the Naive Bayes script.

## Author

**Magdalena Kitzol**

Machine Learning project — GNU Octave / Python / PyCharm

