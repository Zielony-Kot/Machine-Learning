import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# 1. wczytanie danych
df = pd.read_excel("daneSubscribes.xlsx")

print("Podgląd danych:")
print(df.head(), "\n")


# 2. przygotowanie danych
categorical_features = ["Age", "Sex", "Income", "Residence"]
target = "Subscribes"

df_encoded = df.copy()

encoders = {}

# kodowanie kategoryczne
for col in categorical_features:
    enc = LabelEncoder()
    df_encoded[col] = enc.fit_transform(df[col])
    encoders[col] = enc

X = df_encoded[categorical_features]
y = df_encoded[target]


# 3. podział na zbiory treningowy i testowy train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, shuffle=True
)


# 4. NB
nb = CategoricalNB()
nb.fit(X_train, y_train)
nb_pred = nb.predict(X_test)

print("NAIWNY BAYES")
print("Accuracy:", accuracy_score(y_test, nb_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, nb_pred))
print("Report:\n", classification_report(y_test, nb_pred))


# 5. Drzewo decyzyjne
tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)
tree_pred = tree.predict(X_test)

print("DRZEWO DECYZYJNE")
print("Accuracy:", accuracy_score(y_test, tree_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, tree_pred))
print("Report:\n", classification_report(y_test, tree_pred))


# 6. Wizualizacja drzewa decyzyjnego
plt.figure(figsize=(18, 10))
plot_tree(
    tree,
    feature_names=categorical_features,
    class_names=["No Subscribe", "Subscribe"],
    filled=True,
    rounded=True,
    fontsize=10
)
plt.title("Decision Tree Visualization")
plt.show()


# 7. Przykład - predykcja nowego klienta
new_client = {
    "Age": "adult",
    "Sex": "F",
    "Income": "average",
    "Residence": "city"
}

# zamiana na wartości liczbowe
encoded_client = {
    col: encoders[col].transform([new_client[col]])[0]
    for col in categorical_features
}

new_client_df = pd.DataFrame([encoded_client])

print("\nNowy klient (zakodowany):")
print(new_client_df)

print("\nPredykcja dla nowego klienta:")
print("Naiwny Bayes:", nb.predict(new_client_df)[0])
print("Drzewo decyzyjne:", tree.predict(new_client_df)[0])


