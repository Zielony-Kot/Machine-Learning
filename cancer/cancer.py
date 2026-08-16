import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix



# 1. WCZYTANIE i PRZYGOTOWANIE PLIKU CSV

csv_file = "cancerData.csv"

with open(csv_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

sep = ";" if ";" in lines[0] else ","   # wykrycie separatora

rows = [line.strip().split(sep) for line in lines]  # split na kolumny


rows = [[col.replace('"', "") for col in row] for row in rows]  # usuwanie cudzysłowów

# usuwanie pustych kolumn z prawwej strony każdej linii
for i in range(len(rows)):
    while len(rows[i]) > 0 and rows[i][-1] == "":
        rows[i].pop()

# oddzielenie nagłówka i danych
header = rows[0]
data = rows[1:]

# obcięcie danych i nagłówka do wspólnej długości
min_len = min(len(header), min(len(r) for r in data))
header = header[:min_len]
data = [r[:min_len] for r in data]

# DataFrame
df = pd.DataFrame(data, columns=header)
print("Wczytano dane:", df.shape)
print("Kolumny:", list(df.columns))



# 2. WYBÓR TARGETU - diagnosis, konwersja typów

df["diagnosis"] = (df["diagnosis"] == "M").astype(int) # M/B -> 1/0

# usuwanie id
if "id" in df.columns:
    df = df.drop(columns=["id"])

# konwersja X na liczby
X = df.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="coerce")
y = df["diagnosis"]



# 3. CZYSZCZENIE DANYCH

# mediana
X = X.fillna(X.median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)



# 4. PODZIAŁ ZBIORU DANYCH

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("Train:", X_train.shape, "Test:", X_test.shape)



# 5. DRZEWO DECYZYJNE

print("\nDRZEWO DECYZYJNE")

tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)
acc_tree = accuracy_score(y_test, y_pred_tree)

print("Accuracy drzewa decyzyjnego:", acc_tree)
print("Confusion matrix (drzewo decyzyjne):\n", confusion_matrix(y_test, y_pred_tree))

print("\nReguły drzewa decyzyjnego:")
print(export_text(tree, feature_names=list(X.columns)))

print("\nNajważniejsze cechy:")
print(pd.Series(tree.feature_importances_, index=X.columns)
      .sort_values(ascending=False)
      .head(10))



# 6. USTAWIENIA

input_dim = X_train.shape[1]
hidden_dim = 20
output_dim = 1
beta = 1.0

initial_lr = 0.001
momentum = 0.9
max_epochs = 2000
batch_size = 16
lr_inc = 1.01
lr_dec = 0.5
patience = 20
min_lr = 1e-6
max_lr = 0.1


# 7. INICLAIZACJA WAG
W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2/(input_dim + hidden_dim))
b1 = np.zeros((hidden_dim, 1))

W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2/(hidden_dim + output_dim))
b2 = np.zeros((output_dim, 1))

vW1 = np.zeros_like(W1)
vb1 = np.zeros_like(b1)
vW2 = np.zeros_like(W2)
vb2 = np.zeros_like(b2)


# 8. FUNKCJE sigmoid i BCE-loss
sigmoid = lambda x: 1 / (1 + np.exp(-beta * x))
sigmoid_d = lambda a: beta * a * (1 - a)

def bce_loss(y, yhat):
    return -(y * np.log(yhat) + (1-y) * np.log(1-yhat)).mean()

loss_hist = []
lr = initial_lr
best_loss = float("inf")
no_improve = 0


# 9. TRENING
print("\nTRENING")

for epoch in range(max_epochs):

    idx = np.random.permutation(len(X_train))
    Xs = X_train[idx]
    ys = y_train.values[idx]

    epoch_loss = 0
    batches = int(np.ceil(len(X_train)/batch_size))

    for b in range(batches):
        i1 = b * batch_size
        i2 = min((b + 1) * batch_size, len(X_train))

        Xb = Xs[i1:i2].T
        yb = ys[i1:i2].reshape(1, -1)
        B = Xb.shape[1]

        # forward propagation
        Z1 = W1 @ Xb + b1
        A1 = sigmoid(Z1)

        Z2 = W2 @ A1 + b2
        A2 = sigmoid(Z2)

        # clipping
        A2 = np.clip(A2, 1e-8, 1 - 1e-8)

        loss = bce_loss(yb, A2)
        epoch_loss += loss * B

        # backpropagation
        dZ2 = A2 - yb
        dW2 = (1/B) * (dZ2 @ A1.T)
        db2 = (1/B) * np.sum(dZ2, axis=1, keepdims=True)

        dA1 = W2.T @ dZ2
        dZ1 = dA1 * sigmoid_d(A1)
        dW1 = (1/B) * (dZ1 @ Xb.T)
        db1 = (1/B) * np.sum(dZ1, axis=1, keepdims=True)

        # momentum
        vW2 = momentum * vW2 - lr * dW2
        vb2 = momentum * vb2 - lr * db2
        vW1 = momentum * vW1 - lr * dW1
        vb1 = momentum * vb1 - lr * db1

        W2 += vW2
        b2 += vb2
        W1 += vW1
        b1 += vb1

    epoch_loss /= len(X_train)
    loss_hist.append(epoch_loss)

    # adaptacyjny LR
    if epoch_loss < best_loss - 1e-7:
        best_loss = epoch_loss
        no_improve = 0
        lr = min(lr * lr_inc, max_lr)
    else:
        no_improve += 1
        if no_improve >= patience:
            lr = max(lr * lr_dec, min_lr)
            no_improve = 0

    if epoch % 100 == 0:
        print(f"Epoka {epoch:4d} | loss={epoch_loss:.6f} | lr={lr:.6f}")



# 7. TESTOWANIE

Xtest = X_test.T

Z1 = W1 @ Xtest + b1
A1 = sigmoid(Z1)

Z2 = W2 @ A1 + b2
A2 = sigmoid(Z2)
A2 = np.clip(A2, 1e-8, 1 - 1e-8)

y_pred = (A2.flatten() >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nWYNIKI")
print("Accuracy:", acc)
print("Confusion matrix:\n", cm)



# 8. WYKRES

plt.plot(loss_hist)
plt.xlabel("Epoka")
plt.ylabel("Loss (BCE)")
plt.title("Krzywa błędu")
plt.grid(True)
plt.savefig("mlp_loss_python.png", dpi=200)
plt.show()

