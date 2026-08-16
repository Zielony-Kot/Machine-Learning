# XOR Classification — Two-Layer Neural Network

A machine learning student project implementing a **two-layer neural network** capable of solving the classical **XOR (exclusive OR)** classification problem.

The neural network was first implemented in **GNU Octave** and then independently reproduced in **Python**. Both implementations use the same network architecture, parameters and backpropagation algorithm.

The project also includes visualization of the learning process, including:

* changes in the total error,
* outputs of neurons in the hidden layer,
* final network output for all XOR input combinations.

## Project Objective

The goal of the project was to design and implement a neural network capable of learning the XOR logical function.

XOR produces the following results:

| Input X₁ | Input X₂ | Expected Output |
| -------: | -------: | --------------: |
|        0 |        0 |               0 |
|        0 |        1 |               1 |
|        1 |        0 |               1 |
|        1 |        1 |               0 |

Unlike simple linearly separable problems such as AND or OR, XOR is **not linearly separable**.

Therefore, a single-layer perceptron cannot correctly solve the problem. A hidden layer with nonlinear activation is required.

## 🔢 XOR Dataset

The complete dataset consists of only four possible input combinations:

```text id="4v6sra"
X = [0, 0] → T = 0
X = [0, 1] → T = 1
X = [1, 0] → T = 1
X = [1, 1] → T = 0
```

The network must learn this nonlinear mapping from the input values to the expected output.

## Technologies

### GNU Octave

* **GNU Octave**
* Manual neural network implementation
* Forward propagation
* Backpropagation
* Sigmoid activation
* Weight updates
* Learning history
* Data visualization

### Python

* **Python**
* **NumPy**
* **Matplotlib**
* Manual neural network implementation
* Backpropagation
* Learning visualization

## 🚀 Running the Python Version

Open the project in **PyCharm**.

Install the required packages:

```bash id="q8m3vd"
pip install numpy matplotlib
```

Run:

```bash id="n5x7ka"
python xor.py
```

The program trains the neural network and generates the learning-history data and visualizations.

## Running the Octave Version

1. Install **GNU Octave**.
2. Open the `Octave` directory.
3. Make sure all four `.m` files are available.
4. Run the main training/testing script according to the project structure.
5. Observe the generated learning curves and network outputs.

## Author

**Magdalena Kitzol**

Machine Learning project — GNU Octave / Python / Neural Networks / XOR
