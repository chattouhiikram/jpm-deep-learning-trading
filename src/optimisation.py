"""Étape 4 - Amélioration du modèle : recherche d'hyperparamètres GRU / LSTM.

Chaque configuration est entraînée sur le TRAIN, choisie sur la VALIDATION,
et seule la meilleure est évaluée sur le TEST (qui reste donc indépendant).
"""
from pathlib import Path
import os, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RACINE = Path(__file__).resolve().parent.parent
MODELS = RACINE / "models"
RESULTATS = RACINE / "results"

d = np.load(RACINE / "data" / "fenetres.npz")
X_train, y_train, X_val, y_val, X_test, y_test = (d[k] for k in
    ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"])
scaler_y = joblib.load(MODELS / "scaler_y.pkl")

def en_pct(v): return scaler_y.inverse_transform(np.asarray(v).reshape(-1, 1)).ravel() * 100
def mae(a, b): return float(np.mean(np.abs(a - b)))
def rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))

reel_val, reel_test = en_pct(y_val), en_pct(y_test)
MAE_ZERO_VAL, MAE_ZERO_TEST = mae(reel_val, 0), mae(reel_test, 0)
RMSE_ZERO_TEST = rmse(reel_test, 0)

def construire(cfg, n_var):
    Couche = layers.GRU if cfg["cellule"] == "GRU" else layers.LSTM
    m = keras.Sequential([layers.Input(shape=(X_train.shape[1], n_var))])
    for c in range(cfg["couches"]):
        m.add(Couche(cfg["unites"], return_sequences=c < cfg["couches"] - 1))
        m.add(layers.Dropout(cfg["dropout"]))
    m.add(layers.Dense(1))
    m.compile(optimizer=keras.optimizers.Adam(cfg["lr"], clipnorm=1.0), loss=keras.losses.Huber())
    return m

def entrainer(cfg, graine=42):
    tf.keras.utils.set_random_seed(graine)
    m = construire(cfg, X_train.shape[2])
    arret = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    h = m.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=cfg["epochs"],
              batch_size=cfg["batch"], callbacks=[arret], verbose=0)
    return m, h

# ---------- Grille testée (12 configurations) ----------
combinaisons = [(16, 1, 1e-3), (32, 1, 1e-3), (32, 1, 3e-4),
                (64, 1, 1e-3), (64, 1, 3e-4), (32, 2, 1e-3)]   # (neurones, couches, learning rate)
grille = [dict(cellule=c, unites=u, couches=k, lr=lr, dropout=0.2, batch=64, epochs=100)
          for c in ["GRU", "LSTM"] for (u, k, lr) in combinaisons]

lignes = []
for i, cfg in enumerate(grille, 1):
    t0 = time.time()
    m, h = entrainer(cfg)
    p_val = en_pct(m.predict(X_val, verbose=0))
    p_tr = en_pct(m.predict(X_train, verbose=0))
    ligne = {**cfg, "epochs_faites": len(h.history["loss"]),
             "MAE train": mae(en_pct(y_train), p_tr), "MAE val": mae(reel_val, p_val),
             "RMSE val": rmse(reel_val, p_val)}
    lignes.append(ligne)
    print(f"[{i:2d}/{len(grille)}] {cfg['cellule']:4s} {cfg['couches']}x{cfg['unites']:<3d} lr={cfg['lr']:<7} "
          f"MAE val={ligne['MAE val']:.4f} (zéro={MAE_ZERO_VAL:.4f})  {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(lignes).sort_values("MAE val").reset_index(drop=True)
res.to_csv(RESULTATS / "recherche_hyperparametres.csv", sep=";", index=False)
print("\n=== 5 MEILLEURES CONFIGURATIONS (choisies sur la validation) ===")
print(res.head(5)[["cellule", "couches", "unites", "lr", "epochs_faites", "MAE train", "MAE val", "RMSE val"]]
      .round(4).to_string(index=False))

# ---------- Meilleure config : stabilité sur 3 graines + évaluation TEST ----------
meilleure = {k: res.iloc[0][k] for k in ["cellule", "unites", "couches", "lr", "dropout", "batch", "epochs"]}
for k in ["unites", "couches", "batch", "epochs"]: meilleure[k] = int(meilleure[k])
for k in ["lr", "dropout"]: meilleure[k] = float(meilleure[k])

stab, garde, meilleur_score = [], None, None
for g in [1, 2, 3]:
    m, _ = entrainer(meilleure, g)
    pv, pt = en_pct(m.predict(X_val, verbose=0)), en_pct(m.predict(X_test, verbose=0))
    stab.append({"graine": g, "MAE val": mae(reel_val, pv), "MAE test": mae(reel_test, pt),
                 "RMSE test": rmse(reel_test, pt)})
    if meilleur_score is None or stab[-1]["MAE val"] < meilleur_score:
        meilleur_score, garde = stab[-1]["MAE val"], m
stab = pd.DataFrame(stab)
print("\n=== STABILITÉ DE LA MEILLEURE CONFIGURATION (3 graines) ===")
print(stab.round(4).to_string(index=False))
print(f"MAE test moyenne : {stab['MAE test'].mean():.4f} ± {stab['MAE test'].std():.4f} "
      f"| Baseline Zéro : {MAE_ZERO_TEST:.4f}")
print(f"RMSE test moyenne : {stab['RMSE test'].mean():.4f} | Baseline Zéro : {RMSE_ZERO_TEST:.4f}")
ecart = (1 - stab["MAE test"].mean() / MAE_ZERO_TEST) * 100
print("Le modèle bat le Baseline Zéro sur le test" if ecart > 0 else
      "Le modèle ne bat PAS le Baseline Zéro sur le test", f"({ecart:+.2f} % de MAE)")

garde.save(MODELS / "meilleur_modele_optimise.keras")
json.dump(meilleure, open(MODELS / "meilleur_config.json", "w"), indent=2)
print("\nMeilleur modèle enregistré : models/meilleur_modele_optimise.keras", meilleure)