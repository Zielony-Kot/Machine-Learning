# Titanic Survival Prediction — Two-Layer Neural Network

A machine learning academic project implementing a **two-layer neural network** for binary classification of Titanic passengers.

The goal of the project was to predict whether a passenger survived the Titanic disaster based on selected passenger characteristics.

The neural network was implemented independently in two environments:

* **GNU Octave**
* **Python / PyCharm**

The project also includes analysis of the learning process using **MSE loss** and error measurements for both the hidden and output layers.

> **Note:** This is an educational machine learning project. The model is intended to demonstrate neural network implementation and training, not to provide historically or practically reliable predictions outside the given dataset.

## Project Objective

The main objective was to design and implement a two-layer neural network capable of solving a binary classification problem:

```text
Survived = 1 → passenger survived
Survived = 0 → passenger did not survive
```

The project focuses on:

* preprocessing the Titanic dataset,
* implementing a two-layer neural network,
* using sigmoid activation functions,
* implementing backpropagation,
* training using mini-batches,
* analyzing the MSE learning curve,
* monitoring errors in the hidden and output layers,
* comparing implementations in Octave and Python.

## Dataset

The original Titanic dataset was obtained from Kaggle:

[Titanic — Machine Learning from Disaster dataset on Kaggle](https://www.kaggle.com/datasets/mirmurtazazangejo/titanic-machine-learning-fromdisaster?utm_source=chatgpt.com)

The original file was:

```text
train.csv
```

The data was preprocessed in Python and saved as:

```text
train_processed.csv
```

## Technologies

### GNU Octave

* **GNU Octave**
* Manual neural network implementation
* Forward propagation
* Backpropagation
* Sigmoid activation
* Mini-batch gradient descent
* MSE
* Data normalization
* CSV processing

### Python

* **Python**
* **PyCharm**
* **NumPy**
* **pandas**
* **matplotlib**
* Neural network implementation
* Data preprocessing
* Learning curve visualization

## Running the Python Version

Open the Python project in **PyCharm**.

Install the required packages:

```bash
pip install pandas numpy matplotlib
```

Run the data preprocessing script:

```bash
python daneTitanic.py
```

This generates the processed dataset:

```text
train_processed.csv
```

Then run:

```bash
python titanic.py
```

The program trains the neural network and generates the learning statistics and plots.

## Running the Octave Version

1. Install **GNU Octave**.
2. Open the `Octave` directory.
3. Make sure `train_processed.csv` is available.
4. Run the initialization and training scripts according to the project structure.
5. Evaluate the trained model using `testTitanic.m`.
6. Inspect the generated learning curves.

## Dataset Source

The original Titanic dataset was obtained from Kaggle:

[Titanic — Machine Learning from Disaster dataset](https://www.kaggle.com/datasets/mirmurtazazangejo/titanic-machine-learning-fromdisaster?utm_source=chatgpt.com)

## Author

**Magdalena Kitzol**

Machine Learning project — GNU Octave / Python / PyCharm / Neural Networks / Titanic

