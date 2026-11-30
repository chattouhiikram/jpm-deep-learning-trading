"""Étape 1 - Exploration des données JOURNALIÈRES de JPMorgan Chase (JPM).

Le modèle apprend sur les données jusqu'au 31/12/2020 ; le trading simulé
se fait de 2021 jusqu'au dernier jour de bourse complet du fichier.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parent.parent
FICHIER = RACINE / "data" / "JPM_journalier_complet.csv"
RESULTATS = RACINE / "results"
RESULTATS.mkdir(exist_ok=True)

# ---------- 1. Chargement ----------
df = pd.read_csv(FICHIER, sep=";")
print("=== 1. CHARGEMENT ===")
print("Forme (lignes, colonnes) :", df.shape)
print("Colonnes :", list(df.columns))
attendues = ["datetime", "open", "high", "low", "close", "volume"]
manquantes = [c for c in attendues if c not in df.columns]
print("Colonnes manquantes :", manquantes if manquantes else "aucune")

df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values("datetime").reset_index(drop=True)
# Données historiques uniquement (pas de temps réel). Si le fichier a été enregistré
# pendant une séance, sa dernière ligne est une journée incomplète (volume très faible) : on l'enlève.
if df["volume"].iloc[-1] < 0.2 * df["volume"].iloc[-21:-1].median():
    print("Dernière journée incomplète retirée :", df["datetime"].iloc[-1].date())
    df = df.iloc[:-1].reset_index(drop=True)
print("Forme après retrait des journées incomplètes :", df.shape)

print("\n=== 2. PREMIÈRES ET DERNIÈRES LIGNES ===")
print(df.head())
print(df.tail())

print("\n=== 3. TYPES DE DONNÉES ===")
print(df.dtypes)

# ---------- 2. Qualité ----------
print("\n=== 4. VALEURS MANQUANTES ===")
print(df.isna().sum())

print("\n=== 5. DOUBLONS ===")
print("Lignes en double :", df.duplicated().sum())
print("Dates en double  :", df["datetime"].duplicated().sum())

print("\n=== 6. ANOMALIES ===")
incoherent = ((df["high"] < df[["open", "close"]].max(axis=1))
              | (df["low"] > df[["open", "close"]].min(axis=1))
              | (df["high"] < df["low"]))
print("Journées OHLC incohérentes :", int(incoherent.sum()))
print("Prix <= 0 :", int((df[["open", "high", "low", "close"]] <= 0).sum().sum()))
print("Volumes = 0 :", int((df["volume"] == 0).sum()))

# ---------- 3. Fréquence et période ----------
print("\n=== 7. FRÉQUENCE ET PÉRIODE ===")
print("Période :", df["datetime"].min().date(), "->", df["datetime"].max().date())
print("Nombre de jours de bourse :", len(df))
print("Écarts entre deux lignes (en jours) :")
print(df["datetime"].diff().dt.days.value_counts().head(5))
print("(1 = jour suivant, 3 = week-end, 4 = week-end + jour férié)")

print("\n=== 8. STATISTIQUES DESCRIPTIVES ===")
print(df[["open", "high", "low", "close", "volume"]].describe().round(2))

# ---------- 4. Rendements et volatilité ----------
df["rendement"] = df["close"].pct_change()
r = df["rendement"].dropna() * 100
print("\n=== 9. RENDEMENTS JOURNALIERS (en %) ===")
print(r.describe().round(4))
print("Asymétrie (skewness) :", round(r.skew(), 3))
print("Aplatissement (kurtosis) :", round(r.kurt(), 3), "(> 0 = queues épaisses)")
print("Volatilité journalière :", round(r.std(), 3), "%")
print("Volatilité annualisée  :", round(r.std() * np.sqrt(252), 2), "%")
print("Autocorrélation au retard 1 :", round(r.autocorr(1), 4), "(proche de 0 = peu prévisible)")
print("Rendement total sur la période :",
      round((df["close"].iloc[-1] / df["close"].iloc[0] - 1) * 100, 2), "%")
print("Pires journées :")
print(df.nsmallest(3, "rendement")[["datetime", "close", "rendement"]])
print("Meilleures journées :")
print(df.nlargest(3, "rendement")[["datetime", "close", "rendement"]])

df["volatilite_21j"] = df["rendement"].rolling(21).std() * np.sqrt(252) * 100

# ---------- 5. Graphiques ----------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})
ax1.plot(df["datetime"], df["close"], linewidth=0.9)
ax1.set_title("JPMorgan Chase (JPM) - prix de clôture journalier")
ax1.set_ylabel("Prix ($)")
ax1.grid(alpha=0.3)
ax2.bar(df["datetime"], df["volume"], width=1.5)
ax2.set_ylabel("Volume")
ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTATS / "01_prix_volume.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 4))
plt.hist(r, bins=100)
plt.title("Distribution des rendements journaliers (%)")
plt.xlabel("Rendement (%)")
plt.ylabel("Nombre de jours")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTATS / "02_distribution_rendements.png", dpi=150)
plt.close()

plt.figure(figsize=(12, 4))
plt.plot(df["datetime"], df["volatilite_21j"], linewidth=0.9)
plt.title("Volatilité annualisée glissante sur 1 mois (21 jours de bourse)")
plt.ylabel("Volatilité (%)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTATS / "03_volatilite.png", dpi=150)
plt.close()

print("\nGraphiques enregistrés dans results/ :")
for f in sorted(RESULTATS.glob("0*.png")):
    print(" -", f.name)