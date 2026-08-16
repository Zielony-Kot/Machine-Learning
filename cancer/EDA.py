import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Przygotowanie i wczytanie danych

file_path = "cancerData.csv"
df = pd.read_csv(file_path)

# usunięcie pustej ostatniej kolumny
last_col = df.columns[-1]
if last_col == "" or df[last_col].isna().all():
    df = df.iloc[:, :-1]
# usunięcie cudzysłowów z nazw kolumn
df.columns = [c.replace('"', "") for c in df.columns]
# zamiana spacji na podkreślenia
df.columns = df.columns.str.replace(" ", "_")
# konwersja M/B -> 1/0
df["diagnosis"] = (df["diagnosis"] == "M").astype(int)
# usunięcie id
if "id" in df.columns:
    df = df.drop(columns=["id"])
# konwersja cech do wartości numerycznych
X = df.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())
y = df["diagnosis"]

# folder na wyniki
os.makedirs("EDA_results", exist_ok=True)


# 2. Statystyki opisowe

stats = X.describe()
stats.to_csv("EDA_results/statystyki_opisowe.csv")


# 3. Histogramy wybranych cech

features = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "concave_points_worst",
    "perimeter_worst"
]

for feat in features:
    plt.figure(figsize=(6, 4))
    plt.hist(X[feat], bins=30, color="steelblue")
    plt.title(f"Histogram: {feat}")
    plt.xlabel(feat)
    plt.ylabel("Liczba próbek")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"EDA_results/hist_{feat}.png", dpi=200)
    plt.close()


# 4. Boxploty (B vs M)

for feat in features:
    plt.figure(figsize=(6, 4))
    plt.boxplot(
        [X[feat][y == 0], X[feat][y == 1]],
        labels=["Benign", "Malignant"]
    )
    plt.title(f"Boxplot: {feat}")
    plt.ylabel(feat)
    plt.grid(True, alpha=0.3)
    plt.savefig(f"EDA_results/box_{feat}.png", dpi=200)
    plt.close()


# 5. Heatmapa korelacji

corr = X.corr()

plt.figure(figsize=(12, 10))
plt.imshow(corr, cmap="viridis", aspect="auto")
plt.colorbar()
plt.title("Macierz korelacji cech")

plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=6)
plt.yticks(range(len(corr.columns)), corr.columns, fontsize=6)

plt.savefig("EDA_results/correlation_heatmap.png", dpi=200, bbox_inches="tight")
plt.close()






