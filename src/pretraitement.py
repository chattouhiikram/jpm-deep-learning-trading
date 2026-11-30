"""Étape 2 - Prétraitement, séparation et fenêtres temporelles (sans fuite de données).

Découpage chronologique :
- APPRENTISSAGE : toutes les données jusqu'au 31/12/2020
    * entraînement (train) : les premiers 85 %
    * validation (val)     : les derniers 15 %
- TRADING SIMULÉ (test) : du 01/01/2021 jusqu'au dernier jour de bourse complet du fichier
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from config import config as C

FICHIER = C.FICHIER_DONNEES
MODELS = C.MODELS
MODELS.mkdir(exist_ok=True)

TAILLE_FENETRE = 30          # le modèle regarde les 30 derniers jours
COLONNES_ENTREE = ["rendement", "amplitude", "log_volume", "ecart_ma20",
                   "ecart_ma50", "volatilite_21j", "rsi_14"]

# ---------- 1. Chargement et nettoyage ----------
df = pd.read_csv(FICHIER, sep=";")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").drop_duplicates(subset="datetime").reset_index(drop=True)
df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
# Données historiques uniquement (pas de temps réel). Si le fichier a été enregistré
# pendant une séance, sa dernière ligne est une journée incomplète : on la reconnaît
# à son volume très faible (< 20 % de la médiane des 20 jours précédents) et on l'enlève.
if df["volume"].iloc[-1] < 0.2 * df["volume"].iloc[-21:-1].median():
    print("Dernière journée incomplète retirée :", df["datetime"].iloc[-1].date())
    df = df.iloc[:-1].reset_index(drop=True)
print(f"Données : {len(df)} jours, du {df['datetime'].min().date()} au {df['datetime'].max().date()}")

# ---------- 2. Variables (calculées uniquement avec le passé) ----------
df["rendement"] = df["close"].pct_change()
df["amplitude"] = (df["high"] - df["low"]) / df["close"]
df["log_volume"] = np.log1p(df["volume"])
df["ecart_ma20"] = df["close"] / df["close"].rolling(20).mean() - 1
df["ecart_ma50"] = df["close"] / df["close"].rolling(50).mean() - 1
df["volatilite_21j"] = df["rendement"].rolling(21).std()
delta = df["close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
perte = (-delta.clip(upper=0)).rolling(14).mean()
df["rsi_14"] = 100 - 100 / (1 + gain / perte.replace(0, np.nan))

# Cible : le rendement du LENDEMAIN (horizon = 1 jour)
df["cible"] = df["rendement"].shift(-1)

df = df.dropna(subset=COLONNES_ENTREE + ["cible"]).reset_index(drop=True)
df = df[np.isfinite(df[COLONNES_ENTREE]).all(axis=1)].reset_index(drop=True)
print("Lignes utilisables :", len(df))

# ---------- 3. Séparation chronologique ----------
apprentissage = df["datetime"] <= C.DATE_FIN_APPRENTISSAGE
n_app = int(apprentissage.sum())
fin_train = int(n_app * (1 - C.PART_VALIDATION))
fin_val = n_app                                   # la validation s'arrête au 31/12/2020
df["partie"] = "test"
df.loc[:fin_train - 1, "partie"] = "train"
df.loc[fin_train:fin_val - 1, "partie"] = "val"

# Purge : la dernière ligne de train et de val a une cible dans la partie suivante
frontiere = [fin_train - 1, fin_val - 1]
df["purge"] = False
df.loc[frontiere, "purge"] = True

for p in ["train", "val", "test"]:
    d = df[df["partie"] == p]
    print(f"{p:5s} : {len(d):5d} jours | {d['datetime'].min().date()} -> {d['datetime'].max().date()}")

# ---------- 4. Normalisation ajustée sur le TRAIN uniquement ----------
train_ok = (df["partie"] == "train") & ~df["purge"]
scaler_x = StandardScaler().fit(df.loc[train_ok, COLONNES_ENTREE])
scaler_y = StandardScaler().fit(df.loc[train_ok, ["cible"]])
X = scaler_x.transform(df[COLONNES_ENTREE]).astype("float32")
y = scaler_y.transform(df[["cible"]]).ravel().astype("float32")

# ---------- 5. Fenêtres temporelles ----------
def fenetres(partie):
    idx = np.where((df["partie"] == partie) & ~df["purge"])[0]
    idx = idx[idx >= TAILLE_FENETRE - 1]
    Xw = np.stack([X[i - TAILLE_FENETRE + 1:i + 1] for i in idx])
    return Xw, y[idx], idx

donnees = {}
for p in ["train", "val", "test"]:
    Xw, yw, idx = fenetres(p)
    donnees[f"X_{p}"], donnees[f"y_{p}"], donnees[f"idx_{p}"] = Xw, yw, idx
    print(f"Fenêtres {p:5s} : {Xw.shape}  (nombre, jours, variables)")

# ---------- 6. Contrôles anti-fuite ----------
print("\n=== CONTRÔLES ===")
tr = df.loc[train_ok, COLONNES_ENTREE]
print("1. Normaliseur ajusté sur le train seul :", np.allclose(scaler_x.mean_, tr.mean().values))
print("2. Ordre chronologique train < val < test :",
      df.loc[df.partie == "train", "datetime"].max() < df.loc[df.partie == "val", "datetime"].min()
      < df.loc[df.partie == "test", "datetime"].min())
print("3. Apprentissage <= 31/12/2020 < trading :",
      df.loc[df.partie != "test", "datetime"].max() <= pd.Timestamp(C.DATE_FIN_APPRENTISSAGE)
      < df.loc[df.partie == "test", "datetime"].min())
i = donnees["idx_test"][0]
print("4. La cible est bien le rendement du lendemain :",
      np.isclose(df.loc[i, "cible"], df.loc[i + 1, "rendement"]))
print("5. Dernier jour de la 1re fenêtre test = jour de la cible :",
      np.allclose(donnees["X_test"][0][-1], X[i]))

# ---------- 7. Sauvegarde ----------
np.savez_compressed(RACINE / "data" / "fenetres.npz", **donnees)
df.to_csv(RACINE / "data" / "base_preparee.csv", sep=";", index=False)
joblib.dump(scaler_x, MODELS / "scaler_x.pkl")
joblib.dump(scaler_y, MODELS / "scaler_y.pkl")
print("\nFichiers créés : data/fenetres.npz, data/base_preparee.csv, models/scaler_x.pkl, models/scaler_y.pkl")