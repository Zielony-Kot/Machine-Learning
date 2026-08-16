import numpy as np
import matplotlib.pyplot as plt


# sigmoida + pochodna

def sigmoid(x, beta=1.0):
    return 1.0 / (1.0 + np.exp(-beta * x))

def sigmoid_deriv(y, beta=1.0):
    return beta * y * (1 - y)


# model

class TitanicMLP:
    def __init__(self, input_dim, hidden_dim, beta=1.0):
        self.beta = beta
        self.W1 = np.random.uniform(-0.1, 0.1, size=(input_dim + 1, hidden_dim))
        self.W2 = np.random.uniform(-0.1, 0.1, size=(hidden_dim + 1, 1))

    def forward(self, X):
        Xb = np.concatenate(([-1], X))                 # (S+1)
        U1 = np.dot(Xb, self.W1)                       # (K1)
        A1 = sigmoid(U1, self.beta)                    # (K1)

        A1b = np.concatenate(([-1], A1))               # (K1+1)
        U2 = np.dot(A1b, self.W2)                      # (1)
        A2 = sigmoid(U2, self.beta)                    # (1)

        return A1, A2.item()

    def backward(self, X, T, A1, A2, lr):
        # błąd warstwy wyjściowej
        D2 = (A2 - T)

        # błąd warstwy ukrytej
        A1b = np.concatenate(([-1], A1))
        D1 = (self.W2[1:, 0] * D2) * sigmoid_deriv(A1, self.beta)

        # gradienty
        Xb = np.concatenate(([-1], X))

        dW2 = lr * A1b.reshape(-1, 1) * D2
        dW1 = lr * Xb.reshape(-1, 1) * D1.reshape(1, -1)

        # aktualizacja wag
        self.W2 -= dW2
        self.W1 -= dW1

        return abs(D1).mean(), abs(D2)


# funkcja główna

def main():

    DATA_FILE = "train_processed.csv"

    print("Wczytywanie danych...")
    data = np.genfromtxt(DATA_FILE, delimiter=",", skip_header=1)

    T_all = data[:, 0].astype(float)
    P_all = data[:, 1:].astype(float)

    P_all = P_all.T
    T_all = T_all.flatten()

    S, N = P_all.shape
    print(f"Cech: {S}, próbek: {N}")

    # normalizacja min-max
    for i in range(S):
        mn = P_all[i].min()
        mx = P_all[i].max()
        if mx > mn:
            P_all[i] = (P_all[i] - mn) / (mx - mn)
        else:
            P_all[i] = 0.5

    # podział treninggowy/testowy 80/20
    perm = np.random.permutation(N)
    N_train = int(0.8 * N)

    idx_tr = perm[:N_train]
    idx_te = perm[N_train:]

    P_tr = P_all[:, idx_tr]
    T_tr = T_all[idx_tr]

    P_te = P_all[:, idx_te]
    T_te = T_all[idx_te]

    print(f"Train: {P_tr.shape[1]}, Test: {P_te.shape[1]}")

    # parametry
    K1 = 30
    beta = 1.0
    lr = 0.01
    epochs = 5000
    batch_size = 128

    model = TitanicMLP(input_dim=S, hidden_dim=K1, beta=beta)

    mse_hist = []
    d1_hist = []
    d2_hist = []

    print("\nSTART UCZENIA...\n")

    # pętla treningowa
    for ep in range(1, epochs + 1):

        order = np.random.permutation(N_train)

        mse_acc = 0
        d1_acc = 0
        d2_acc = 0
        cnt = 0

        # mini-batche
        for start in range(0, N_train, batch_size):

            batch_idx = order[start:start+batch_size]

            for id in batch_idx:
                X = P_tr[:, id]
                T = T_tr[id]

                A1, A2 = model.forward(X)
                d1, d2 = model.backward(X, T, A1, A2, lr)

                mse_acc += (T - A2) ** 2
                d1_acc += d1
                d2_acc += d2
                cnt += 1

        mse_hist.append(mse_acc / cnt)
        d1_hist.append(d1_acc / cnt)
        d2_hist.append(d2_acc / cnt)

        if ep % (epochs // 10) == 0:
            print(f"Ep {ep}/{epochs} | MSE={mse_hist[-1]:.4f} | D1={d1_hist[-1]:.5f} | D2={d2_hist[-1]:.5f}")

    print("\nUczenie zakończone.\n")

    # test
    print("Testowanie...")

    Y_pred = []
    for k in range(len(T_te)):
        _, A2 = model.forward(P_te[:, k])
        Y_pred.append(A2)

    Y_pred = np.array(Y_pred)
    Y_class = (Y_pred > 0.5).astype(int)

    accuracy = (Y_class == T_te).mean() * 100
    print(f"Accuracy (dokładność) na teście: {accuracy:.2f}%")

    # wykresy
    plt.figure(figsize=(7,4))
    plt.plot(mse_hist)
    plt.title("MSE Titanic")
    plt.xlabel("Epoka")
    plt.ylabel("MSE")
    plt.grid(True)

    plt.figure(figsize=(7,4))
    plt.plot(d1_hist)
    plt.title("Średni błąd warstwy ukrytej")
    plt.xlabel("Epoka")
    plt.ylabel("Błąd |D1|")
    plt.grid(True)

    plt.figure(figsize=(7,4))
    plt.plot(d2_hist)
    plt.title("Średni błąd warstwy wyjściowej")
    plt.xlabel("Epoka")
    plt.ylabel("Błąd |D2|")
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()



