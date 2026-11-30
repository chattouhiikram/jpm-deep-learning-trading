"""Mise à jour quotidienne des données de JPMorgan Chase (JPM).

Le script NE remplace PAS l'historique : il garde le fichier existant
(qui commence le 12/01/2007) et ajoute seulement les nouveaux jours de bourse TERMINÉS.
La journée en cours n'est jamais ajoutée : elle n'est pas terminée.

Source principale : Twelve Data (gratuit avec une clé personnelle, plan "Basic").
   -> Crée un compte sur https://twelvedata.com, copie ta clé API,
      puis mets-la SEULE dans le fichier  cle_twelvedata.txt  à la racine du projet.
      (Ne partage pas ce fichier : c'est ta clé personnelle.)
Source de secours : yfinance (Yahoo Finance), si elle est disponible.
Si aucune source ne marche, le fichier existant n'est PAS modifié.

À lancer chaque soir après la clôture de Wall Street (après 22 h, heure du Maroc).
"""
from pathlib import Path
import pandas as pd
import requests

RACINE = Path(__file__).resolve().parent.parent
fichier_csv = RACINE / "data" / "JPM_journalier_complet.csv"
fichier_cle = RACINE / "cle_twelvedata.txt"
COLONNES = ["datetime", "open", "high", "low", "close", "volume"]

# ---------- 1. Données existantes ----------
ancien = pd.read_csv(fichier_csv, sep=";")
ancien["datetime"] = pd.to_datetime(ancien["datetime"])
ancien = ancien.sort_values("datetime").reset_index(drop=True)
# Si la dernière ligne a été enregistrée pendant une séance (volume très faible), on l'enlève
if ancien["volume"].iloc[-1] < 0.2 * ancien["volume"].iloc[-21:-1].median():
    print("Ancienne dernière journée incomplète retirée :", ancien["datetime"].iloc[-1].date())
    ancien = ancien.iloc[:-1].reset_index(drop=True)
dernier_jour = ancien["datetime"].max()
aujourdhui = pd.Timestamp.today().normalize()
debut = (dernier_jour - pd.Timedelta(days=10)).strftime("%Y-%m-%d")   # petite marge
fin = aujourdhui.strftime("%Y-%m-%d")
print(f"Données actuelles : jusqu'au {dernier_jour.date()} | recherche des jours suivants...")


def nettoyer(df):
    """Met une source au format du projet : datetime, open, high, low, close, volume."""
    df = df[COLONNES].copy()
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None).dt.normalize()
    for c in COLONNES[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna()


def depuis_twelvedata():
    if not fichier_cle.exists():
        print(f"Twelve Data : fichier de clé introuvable ({fichier_cle.name}).")
        return None
    cle = fichier_cle.read_text(encoding="utf-8").strip()
    reponse = requests.get("https://api.twelvedata.com/time_series", timeout=30, params={
        "symbol": "JPM", "interval": "1day", "start_date": debut, "end_date": fin,
        "order": "ASC", "apikey": cle,
    })
    data = reponse.json()
    if data.get("status") != "ok":
        print("Twelve Data : erreur ->", data.get("message", data))
        return None
    return nettoyer(pd.DataFrame(data["values"]))


def depuis_yfinance():
    try:
        import yfinance as yf
    except ImportError:
        return None
    d = yf.download("JPM", start=debut, end=fin, interval="1d", auto_adjust=False, progress=False)
    if d is None or d.empty:
        return None
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.reset_index()
    d.columns = [str(c).strip().lower() for c in d.columns]
    return nettoyer(d.rename(columns={"date": "datetime"}))


# ---------- 2. Téléchargement ----------
nouveau, source = None, None
for nom, fonction in [("Twelve Data", depuis_twelvedata), ("yfinance", depuis_yfinance)]:
    try:
        resultat = fonction()
    except Exception as e:
        print(f"{nom} indisponible :", e)
        resultat = None
    if resultat is not None and not resultat.empty:
        nouveau, source = resultat, nom
        break

if nouveau is None:
    raise SystemExit(
        "Aucune source n'a renvoyé de données.\n"
        "- Vérifie que ta clé Twelve Data est bien dans cle_twelvedata.txt (à la racine du projet).\n"
        "- Vérifie ta connexion Internet.\n"
        "Le fichier de données existant n'a PAS été modifié."
    )

# ---------- 3. Ajout des seuls jours nouveaux et terminés ----------
nouveau = nouveau[(nouveau["datetime"] > dernier_jour) & (nouveau["datetime"] < aujourdhui)]
if nouveau.empty:
    print(f"Source : {source} | aucun nouveau jour de bourse terminé après le {dernier_jour.date()}.")
else:
    print(f"Source : {source} | {len(nouveau)} nouveau(x) jour(s) ajouté(s) :")
    print(nouveau.to_string(index=False))

tout = (pd.concat([ancien, nouveau], ignore_index=True)
        .drop_duplicates(subset="datetime", keep="first")
        .sort_values("datetime").reset_index(drop=True))
tout["datetime"] = tout["datetime"].dt.strftime("%Y-%m-%d")
tout["volume"] = tout["volume"].round().astype("int64")
tout.to_csv(fichier_csv, sep=";", index=False)
print(f"\nFichier à jour : {len(tout)} jours, du {tout['datetime'].iloc[0]} au {tout['datetime'].iloc[-1]}")