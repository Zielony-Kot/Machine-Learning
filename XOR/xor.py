import numpy as np
import matplotlib.pyplot as plt


def initXor(S, K1, K2):
    W1 = np.random.rand(S + 1, K1) * 0.2 - 0.1  # wagi wejście -> ukryta (+ bias)
    W2 = np.random.rand(K1 + 1, K2) * 0.2 - 0.1  # wagi ukryta -> wyjście (+ bias)
    return W1, W2


def dzialajXor(W1, W2, X):
    beta = 5
    X1 = np.concatenate(([-1], X))  # dodanie biasu
    U1 = W1.T @ X1
    Y1 = 1 / (1 + np.exp(-beta * U1))  # wyjście warstwy ukrytej

    X2 = np.concatenate(([-1], Y1))  # dodanie biasu
    U2 = W2.T @ X2
    Y2 = 1 / (1 + np.exp(-beta * U2))  # wyjście sieci
    return Y1, Y2


def uczXor(W1, W2, X, T, eta, epoki):
    beta = 5
    S = X.shape[0]
    K1 = W1.shape[1]
    K2 = W2.shape[1]

    err_history = np.zeros(epoki)
    Y1_history = np.zeros((K1, X.shape[1], epoki))
    Y2_history = np.zeros((K2, X.shape[1], epoki))

    for n in range(epoki):
        total_error = 0
        for i in range(X.shape[1]):
            xi = X[:, i]
            ti = T[:, i]
            Y1, Y2 = dzialajXor(W1, W2, xi)

            # zapis wyjść
            Y1_history[:, i, n] = Y1
            Y2_history[:, i, n] = Y2

            # błąd
            E = ti - Y2
            total_error += np.sum(E ** 2)

            # backpropagation
            delta2 = beta * E * Y2 * (1 - Y2)
            delta1 = beta * Y1 * (1 - Y1) * (W2[1:, :] @ delta2)

            # aktualizacja wag
            W2 += eta * np.outer(np.concatenate(([-1], Y1)), delta2)
            W1 += eta * np.outer(np.concatenate(([-1], xi)), delta1)
        err_history[n] = total_error
    return W1, W2, err_history, Y1_history, Y2_history


def main():
    # dane XOR
    X = np.array([[0, 0, 1, 1],
                  [0, 1, 0, 1]])
    T = np.array([[0, 1, 1, 0]])

    # parametry sieci
    S = 2;
    K1 = 2;
    K2 = 1
    eta = 0.5
    epoki = 5000

    # inicjalizacja wag
    W1, W2 = initXor(S, K1, K2)

    # uczenie
    W1, W2, err_history, Y1_history, Y2_history = uczXor(W1, W2, X, T, eta, epoki)

    # wyniki po uczeniu
    print("Wyniki sieci po uczeniu:")
    for i in range(X.shape[1]):
        Y1, Y2 = dzialajXor(W1, W2, X[:, i])
        print(f"Wejście: [{X[0, i]} {X[1, i]}] -> Wyjście: {Y2[0]:.4f}, Oczekiwane: {T[0, i]}")

    # wykres błędu
    plt.figure()
    plt.plot(err_history, linewidth=2)
    plt.xlabel("Epoka")
    plt.ylabel("Błąd całkowity")
    plt.title("Zmiana błędu w czasie uczenia")
    plt.grid(True)

    # wyjścia warstwy ukrytej
    plt.figure()
    for j in range(K1):
        for i in range(X.shape[1]):
            plt.plot(Y1_history[j, i, :], label=f'Neuron {j + 1}, X=[{X[0, i]} {X[1, i]}]')
    plt.xlabel("Epoka")
    plt.ylabel("Wyjście warstwy ukrytej")
    plt.title("Wyjścia neuronów warstwy ukrytej")
    plt.legend()
    plt.grid(True)

    # wyjście sieci
    plt.figure()
    for i in range(X.shape[1]):
        plt.plot(Y2_history[0, i, :], label=f"X=[{X[0, i]} {X[1, i]}]")
    plt.xlabel("Epoka")
    plt.ylabel("Wyjście sieci")
    plt.title("Wyjście sieci w czasie uczenia")
    plt.legend()
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
