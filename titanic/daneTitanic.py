import pandas as pd
import numpy as np

df = pd.read_csv("train.csv")

# usunięcie zbędnych kolumn
df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

# Sex binarnie
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# imputacja Age (medianą w grupie Pclass+Sex)
df["Age"] = df["Age"].fillna(df.groupby(["Pclass", "Sex"])["Age"].transform("median"))

# Fare: brakujące → mediana i log-transform
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Fare_log"] = np.log1p(df["Fare"])
df = df.drop("Fare", axis=1)

# Embarked → one-hot
df["Embarked"] = df["Embarked"].fillna("S")
emb = pd.get_dummies(df["Embarked"], prefix="Embarked")
df = pd.concat([df.drop("Embarked", axis=1), emb], axis=1)

# normalizacja Z-score
cols_to_norm = ["Pclass", "Age", "SibSp", "Parch", "Fare_log"]
df[cols_to_norm] = (df[cols_to_norm] - df[cols_to_norm].mean()) / df[cols_to_norm].std()

df.to_csv("train_processed.csv", index=False)

print("✔ Zapisano train_processed.csv")
print("Wymiary:", df.shape)
print("Kolumny:", df.columns.tolist())
