# Breast Cancer Classification — Neural Network & Decision Tree

A machine learning academic project focused on the classification of breast tumors as **benign** or **malignant** using morphological features obtained from fine-needle aspiration biopsy data.

The project compares two machine learning approaches:

* a **two-layer neural network** with adaptive learning rate and momentum,
* a **Decision Tree**.

The implementations were developed in two environments:

* **GNU Octave** — two-layer neural network,
* **Python / PyCharm** — two-layer neural network and Decision Tree, together with exploratory data analysis (EDA).

> **Important:** This project is an educational machine learning experiment. The models and results presented here are not intended for clinical diagnosis or medical decision-making.

## Project Objective

The main objective was to design and evaluate a classification model capable of distinguishing between:

```text id="v8m4pc"
Benign     → 0
Malignant  → 1
```

based on 30 numerical morphological features describing cell nuclei obtained from digitized fine-needle aspiration images.

## Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic) Data Set** obtained from Kaggle.

Source:

[Breast Cancer Wisconsin Diagnostic Dataset — Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data?utm_source=chatgpt.com)

The downloaded dataset was saved for the project as:

```text id="k7r3mw"
cancerData.csv
```

## Technologies

### GNU Octave

* **GNU Octave**
* Manual neural network implementation
* Forward propagation
* Backpropagation
* Sigmoid activation
* Binary Cross-Entropy
* Momentum
* Adaptive learning rate
* Data normalization
* CSV processing

### Python

* **Python**
* **PyCharm**
* **pandas**
* **NumPy**
* **matplotlib**
* **scikit-learn**

## Running the Python Version

1. Open the project in PyCharm.

2. Install the required packages:

```bash id="m7c2xp"
pip install pandas numpy matplotlib scikit-learn
```

3. Make sure `cancerData.csv` is available in the expected directory.

4. Run the Python script.

The program performs data preparation, model training, evaluation and analysis.

## Running the Octave Version

1. Install GNU Octave.
2. Open the `Octave` project directory.
3. Make sure `cancerData.csv` is available.
4. Run:

```text id="x5q9mk"
cancer.m
```

The script loads the dataset, trains the neural network and evaluates its performance.

## Dataset Source

The dataset used in this project originates from the Breast Cancer Wisconsin (Diagnostic) dataset available through Kaggle.

[Kaggle — Breast Cancer Wisconsin Diagnostic Dataset](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data?utm_source=chatgpt.com)

## Author

**Magdalena Kitzol**

Machine Learning project — GNU Octave / Python / PyCharm
