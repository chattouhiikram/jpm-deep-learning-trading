"""Étape 3 - Modèles GRU et LSTM : entraînement, évaluation et comparaison au Baseline Zéro."""
from pathlib import Path
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RACINE = Path(__file__).resolve().parent.parent
MODELS = RACINE / "models"
RESULTATS = RACINE / "results"
RESULTATS.mkdir(exist_ok=True)

# ---------- 1. Chargement des fenêtres préparées à l'étape 2 ----------
d = np.load(RACINE / "data" / "fenetres.npz")
X_train, y_train = d["X_train"], d["y_train"]
X_val, y_val = d["X_val"], d["y_val"]
X_test, y_test = d["X_test"], d["y_test"]
scaler_y = joblib.load(MODELS / "scaler_y.pkl")
base = pd.read_csv(RACINE / "data" / "base_preparee.csv", sep=";", parse_dates=["datetime"])
dates_test = base["datetime"].values[d["idx_test"]]

def en_pct(y_norm):
    """Remet la cible normalisée en rendement réel (%)."""
    return scaler_y.inverse_transform(np.asarray(y_norm).reshape(-1, 1)).ravel() * 100

def mae(a, b): return float(np.mean(np.abs(a - b)))
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def direction(a, b):
    m = a != 0
    return float(np.mean(np.sign(a[m]) == np.sign(b[m])) * 100)

reel = {"val": en_pct(y_val), "test": en_pct(y_test)}

# ---------- 2. Construction d'un modèle ----------
def construire(type_couche, n_variables, unites=32, dropout=0.2, lr=1e-3):
    Couche = layers.GRU if type_couche == "GRU" else layers.LSTM
    modele = keras.Sequential([
        layers.Input(shape=(X_train.shape[1], n_variables)),
        Couche(unites),
        layers.Dropout(dropout),
        layers.Dense(16, activation="relu"),
        layers.Dense(1),
    ])
    # Huber : moins sensible aux journées extrêmes (krachs) que la MSE
    modele.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                   loss=keras.losses.Huber())
    return modele

# ---------- 3. Entraînement GRU puis LSTM ----------
resultats, predictions, historiques = [], {}, {}
for nom in ["GRU", "LSTM"]:
    tf.keras.utils.set_random_seed(42)
    modele = construire(nom, X_train.shape[2])
    arret = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                          restore_best_weights=True)
    h = modele.fit(X_train, y_train, validation_data=(X_val, y_val),
                   epochs=100, batch_size=64, callbacks=[arret], verbose=2)
    historiques[nom] = h.history
    modele.save(MODELS / f"{nom.lower()}_journalier.keras")
    predictions[nom] = {s: en_pct(modele.predict(X, verbose=0))
                        for s, X in [("val", X_val), ("test", X_test)]}
    print(f"{nom} : arrêt à l'époque {len(h.history['loss'])}, "
          f"meilleure époque {int(np.argmin(h.history['val_loss'])) + 1}")

# ---------- 4. Baselines ----------
predictions["Baseline Zéro"] = {s: np.zeros_like(reel[s]) for s in reel}
# Persistance : on prévoit pour demain le rendement d'aujourd'hui
predictions["Persistance"] = {s: base["rendement"].values[d[f"idx_{s}"]] * 100 for s in reel}

# ---------- 5. Tableau des métriques ----------
for nom, p in predictions.items():
    ligne = {"Modèle": nom}
    for s in ["val", "test"]:
        ligne[f"MAE {s}"] = mae(reel[s], p[s])
        ligne[f"RMSE {s}"] = rmse(reel[s], p[s])
    ligne["Direction test %"] = direction(reel["test"], p["test"])
    resultats.append(ligne)
tableau = pd.DataFrame(resultats)
z = tableau.set_index("Modèle").loc["Baseline Zéro"]
tableau["Gain MAE vs Zéro test %"] = (1 - tableau["MAE test"] / z["MAE test"]) * 100
tableau["Gain RMSE vs Zéro test %"] = (1 - tableau["RMSE test"] / z["RMSE test"]) * 100
tableau.to_csv(RESULTATS / "metriques_modeles.csv", sep=";", index=False)
print("\n=== RÉSULTATS (rendement journalier en %) ===")
print(tableau.round(4).to_string(index=False))

# ---------- 6. Graphiques ----------
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, nom in zip(axs, ["GRU", "LSTM"]):
    ax.plot(historiques[nom]["loss"], label="Entraînement")
    ax.plot(historiques[nom]["val_loss"], label="Validation")
    ax.set_title(f"Courbes d'apprentissage - {nom}")
    ax.set_xlabel("Époque"); ax.set_ylabel("Perte (Huber)")
    ax.grid(alpha=0.3); ax.legend()
plt.tight_layout()
plt.savefig(RESULTATS / "04_courbes_apprentissage.png", dpi=150)
plt.close()

n = 120  # les 120 derniers jours du test
plt.figure(figsize=(12, 4.5))
plt.plot(dates_test[-n:], reel["test"][-n:], color="grey", linewidth=1, label="Rendement réel")
plt.plot(dates_test[-n:], predictions["GRU"]["test"][-n:], linewidth=2, label="GRU")
plt.plot(dates_test[-n:], predictions["LSTM"]["test"][-n:], linewidth=2, label="LSTM")
plt.axhline(0, color="black", linestyle="--", linewidth=1, label="Baseline Zéro")
plt.title("Test - rendements réels vs prévus (120 derniers jours)")
plt.ylabel("Rendement journalier (%)")
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig(RESULTATS / "05_reel_vs_prevu.png", dpi=150)
plt.close()

noms = ["Baseline Zéro", "Persistance", "GRU", "LSTM"]
t = tableau.set_index("Modèle").loc[noms]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, met in zip(axs, ["MAE", "RMSE"]):
    x = np.arange(len(noms))
    ax.bar(x - 0.2, t[f"{met} val"], 0.4, label="Validation")
    ax.bar(x + 0.2, t[f"{met} test"], 0.4, label="Test")
    ax.set_xticks(x, noms); ax.set_title(f"{met} (plus bas = mieux)")
    ax.grid(alpha=0.3, axis="y"); ax.legend()
plt.tight_layout()
plt.savefig(RESULTATS / "06_comparaison_mae_rmse.png", dpi=150)
plt.close()

print("\nModèles enregistrés dans models/, graphiques 04 à 06 dans results/")
