"""Trading simulé en temps réel, une décision par jour PENDANT la séance - AUCUN argent réel.

Le modèle a été entraîné sur des données JOURNALIÈRES : il prend donc une décision par jour.
Cette décision est prise pendant que Wall Street est OUVERT, dans les 90 dernières minutes
de la séance, avec le prix en temps réel :
1. Récupère le cours actuel de JPM (Twelve Data /quote, secours : yfinance).
2. Construit la journée en cours (provisoire) avec ce cours et l'ajoute à l'historique.
3. Agent 1 : le modèle enregistré prévoit le rendement du prochain jour.
4. Agent 2 : décision BUY / SELL / HOLD (même règle et même seuil que le backtest).
5. Agent 3 : contrôle des risques.
6. Agent 4 : exécution virtuelle AU PRIX EN TEMPS RÉEL + bloc ajouté à la blockchain.
7. Sauvegarde l'état du portefeuille pour le jour suivant.

    python simulation/trading_quotidien.py             -> décide si l'heure le permet
    python simulation/trading_quotidien.py --verifier  -> dit seulement s'il faut décider maintenant
Variable d'environnement FORCER=1 : décide à n'importe quelle heure de la séance (test manuel).
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np
import pandas as pd

from config import config as C

DOSSIER_LIVE = C.RESULTATS / "live"
FICHIER_ETAT = DOSSIER_LIVE / "etat_portefeuille.json"
FICHIER_JOURNAL = DOSSIER_LIVE / "journal_live.csv"
FICHIER_CHAINE = DOSSIER_LIVE / "blockchain_live.json"
FICHIER_CLE = RACINE / "cle_twelvedata.txt"

NEW_YORK = ZoneInfo("America/New_York")
OUVERTURE, CLOTURE = 9 * 60 + 30, 16 * 60        # séance de Wall Street : 9h30 - 16h00 (heure de New York)
FENETRE_DECISION = 90                             # on décide pendant les 90 dernières minutes

TAILLE_FENETRE = 30
COLONNES_ENTREE = ["rendement", "amplitude", "log_volume", "ecart_ma20",
                   "ecart_ma50", "volatilite_21j", "rsi_14"]


# ---------------------------------------------------------------- horaires
def lire_etat():
    if FICHIER_ETAT.exists():
        return json.loads(FICHIER_ETAT.read_text(encoding="utf-8"))
    return None


def faut_il_decider(maintenant, forcer):
    """Retourne (True/False, explication)."""
    minutes = maintenant.hour * 60 + maintenant.minute
    if maintenant.weekday() >= 5:
        return False, "week-end : Wall Street est fermé"
    if not OUVERTURE <= minutes < CLOTURE:
        return False, f"hors séance ({maintenant:%H:%M} à New York, séance 09:30-16:00)"
    if not forcer and minutes < CLOTURE - FENETRE_DECISION:
        return False, (f"trop tôt ({maintenant:%H:%M} à New York) : la décision est prise "
                       f"pendant les {FENETRE_DECISION} dernières minutes de la séance")
    etat = lire_etat()
    if etat and etat["dernier_jour_traite"] and \
            pd.Timestamp(etat["dernier_jour_traite"]).date() >= maintenant.date():
        return False, f"décision du {maintenant.date()} déjà prise"
    return True, f"séance ouverte ({maintenant:%H:%M} à New York) : décision maintenant"


# ---------------------------------------------------------------- cours en temps réel
def cours_twelvedata():
    import requests
    if not FICHIER_CLE.exists():
        print("Twelve Data : fichier de clé introuvable.")
        return None
    cle = FICHIER_CLE.read_text(encoding="utf-8").strip()
    q = requests.get("https://api.twelvedata.com/quote", timeout=30,
                     params={"symbol": "JPM", "interval": "1day", "apikey": cle}).json()
    if "close" not in q:
        print("Twelve Data : erreur ->", q.get("message", q))
        return None
    ouvert = q.get("is_market_open")
    return {"date": pd.Timestamp(q["datetime"]).date(), "open": float(q["open"]),
            "high": float(q["high"]), "low": float(q["low"]), "close": float(q["close"]),
            "volume": float(q.get("volume") or 0),
            "marche_ouvert": None if ouvert is None else bool(ouvert), "source": "Twelve Data"}


def cours_yfinance():
    import yfinance as yf
    d = yf.Ticker("JPM").history(period="1d", interval="1m")
    if d is None or d.empty:
        return None
    return {"date": d.index[-1].tz_convert(NEW_YORK).date(), "open": float(d["Open"].iloc[0]),
            "high": float(d["High"].max()), "low": float(d["Low"].min()),
            "close": float(d["Close"].iloc[-1]), "volume": float(d["Volume"].sum()),
            "marche_ouvert": None, "source": "yfinance"}


def cours_temps_reel():
    for fonction in (cours_twelvedata, cours_yfinance):
        try:
            c = fonction()
        except Exception as e:
            print(f"{fonction.__name__} indisponible :", e)
            c = None
        if c:
            return c
    return None


# ---------------------------------------------------------------- variables du modèle
def variables(df):
    """Mêmes variables que src/pretraitement.py (calculées uniquement avec le passé)."""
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
    return df


def choisir_modele():
    for nom in ["meilleur_modele_optimise.keras", "gru_journalier.keras"]:
        if (C.MODELS / nom).exists():
            return C.MODELS / nom
    raise SystemExit("Aucun modèle trouvé dans models/ : lance d'abord python main.py")


def seuil_retenu():
    """Seuil choisi sur la validation par simulation/backtest.py (meilleur Sharpe)."""
    f = C.RESULTATS / "reglage_seuil_validation.csv"
    if not f.exists():
        raise SystemExit("results/reglage_seuil_validation.csv introuvable : lance d'abord python main.py")
    r = pd.read_csv(f, sep=";")
    return float(r.sort_values("Sharpe val", ascending=False).iloc[0]["seuil"])


# ---------------------------------------------------------------- programme principal
def main():
    maintenant = datetime.now(NEW_YORK)
    forcer = os.environ.get("FORCER") == "1"
    decider, raison = faut_il_decider(maintenant, forcer)

    if "--verifier" in sys.argv:            # utilisé par GitHub Actions avant d'installer TensorFlow
        print(raison)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"decider={'oui' if decider else 'non'}\n")
        return
    if not decider:
        print("Pas de décision :", raison)
        return

    # ---------- 1. Cours en temps réel ----------
    cours = cours_temps_reel()
    if cours is None:
        raise SystemExit("Impossible d'obtenir le cours en temps réel (Twelve Data et yfinance).")
    aujourdhui = maintenant.date()
    if cours["marche_ouvert"] is False or cours["date"] != aujourdhui:
        print(f"Pas de séance aujourd'hui ({aujourdhui}) : jour férié ou marché fermé. Rien à faire.")
        return
    prix = cours["close"]
    # Le volume de la journée n'est pas terminé : on l'estime pour une séance complète
    fraction = max(0.1, min(1.0, (maintenant.hour * 60 + maintenant.minute - OUVERTURE) / (CLOTURE - OUVERTURE)))
    volume_estime = cours["volume"] / fraction
    print(f"Cours en temps réel ({cours['source']}) à {maintenant:%H:%M} New York : {prix:.2f} $")

    # ---------- 2. Historique + journée en cours ----------
    df = pd.read_csv(C.FICHIER_DONNEES, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[df["datetime"].dt.date < aujourdhui]
    df = df.sort_values("datetime").drop_duplicates(subset="datetime").reset_index(drop=True)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    df = pd.concat([df, pd.DataFrame([{"datetime": pd.Timestamp(aujourdhui), "open": cours["open"],
                                       "high": cours["high"], "low": cours["low"], "close": prix,
                                       "volume": volume_estime}])], ignore_index=True)
    df = variables(df)
    df = df[np.isfinite(df[COLONNES_ENTREE]).all(axis=1)].reset_index(drop=True)

    # ---------- 3. État du portefeuille (ou démarrage) ----------
    import joblib
    from agents.agent_prevision import AgentPrevision
    from agents.agent_strategie import AgentStrategie
    from agents.agent_risques import AgentRisques
    from agents.agent_execution import AgentExecution
    from blockchain.blockchain import Blockchain
    from simulation.portefeuille import Portefeuille

    DOSSIER_LIVE.mkdir(parents=True, exist_ok=True)
    etat = lire_etat() or {"date_debut": str(aujourdhui), "dernier_jour_traite": None,
                           "cash": C.CAPITAL_INITIAL, "quantite": 0, "prix_moyen_achat": 0.0,
                           "frais_totaux": 0.0, "trades_fermes": [], "plus_haut": None, "pause_restante": 0}
    pf = Portefeuille(C.CAPITAL_INITIAL, C.FRAIS_TRANSACTION)
    pf.cash, pf.quantite = etat["cash"], etat["quantite"]
    pf.prix_moyen_achat, pf.frais_totaux = etat["prix_moyen_achat"], etat["frais_totaux"]
    pf.trades_fermes = list(etat["trades_fermes"])

    # ---------- 4. Agent 1 : prévision sur les 30 derniers jours (dont aujourd'hui) ----------
    scaler_x = joblib.load(C.MODELS / "scaler_x.pkl")
    agent1 = AgentPrevision(choisir_modele(), C.FICHIER_FENETRES, C.MODELS / "scaler_y.pkl")
    fenetre = scaler_x.transform(df[COLONNES_ENTREE].iloc[-TAILLE_FENETRE:]).astype("float32")
    p = agent1.modele.predict(fenetre[np.newaxis], verbose=0)
    prevision = float(agent1.scaler_y.inverse_transform(p.reshape(-1, 1)).ravel()[0] * 100)
    msg1 = {"agent": agent1.nom, "index_jour": int(len(df) - 1), "prevision_pct": prevision}

    # ---------- 5. Agent 2 : stratégie ----------
    mm_c = df["close"].rolling(C.MM_COURTE).mean().iloc[-1]
    mm_l = df["close"].rolling(C.MM_LONGUE).mean().iloc[-1]
    agent2 = AgentStrategie(agent1.previsions_validation(), seuil_retenu())
    msg2 = agent2.decider(msg1, en_position=pf.quantite > 0, tendance_baissiere=mm_c < mm_l)

    # ---------- 6. Agent 3 : risques (avec sa mémoire des jours précédents) ----------
    agent3 = AgentRisques(C.EXPOSITION_MAX, C.FRACTION_PAR_ACHAT, C.PERTE_MAX,
                          C.CASH_MINIMUM, C.FRAIS_TRANSACTION)
    agent3.plus_haut, agent3.pause_restante = etat["plus_haut"], etat["pause_restante"]
    msg3 = agent3.evaluer(msg2, pf, prix)

    # ---------- 7. Agent 4 : exécution au prix en temps réel + blockchain ----------
    if FICHIER_CHAINE.exists():
        chaine = Blockchain.charger(FICHIER_CHAINE)
        valide, message = chaine.est_valide()
        if not valide:
            raise SystemExit(f"Blockchain du trading quotidien corrompue : {message}. Arrêt.")
    else:
        chaine = Blockchain(C.DIFFICULTE_MINAGE)
    agent4 = AgentExecution(pf, chaine)
    agent4.executer(msg3, pd.Timestamp(aujourdhui), prix)

    # ---------- 8. Sauvegardes ----------
    ligne = pd.DataFrame(agent4.journal)
    ligne["heure_new_york"] = f"{maintenant:%H:%M}"
    ligne["source_prix"] = cours["source"]
    if FICHIER_JOURNAL.exists():
        ligne = pd.concat([pd.read_csv(FICHIER_JOURNAL, sep=";"), ligne], ignore_index=True)
    ligne.to_csv(FICHIER_JOURNAL, sep=";", index=False)
    chaine.exporter(FICHIER_CHAINE)
    etat.update(dernier_jour_traite=str(aujourdhui), cash=pf.cash, quantite=int(pf.quantite),
                prix_moyen_achat=pf.prix_moyen_achat, frais_totaux=pf.frais_totaux,
                trades_fermes=pf.trades_fermes, plus_haut=agent3.plus_haut,
                pause_restante=agent3.pause_restante,
                valeur=round(pf.valeur(prix), 2), dernier_prix=prix)
    FICHIER_ETAT.write_text(json.dumps(etat, indent=1, ensure_ascii=False), encoding="utf-8")

    e = agent4.journal[-1]
    print(f"Jour : {aujourdhui} | décision à {maintenant:%H:%M} (New York), marché ouvert")
    print(f"Prévision du prochain rendement : {prevision:+.3f} %")
    print(f"Décision : {msg2['signal']} -> action exécutée : {e['action']} ({e['quantite']} actions à {prix:.2f} $)")
    print(f"Contrôle risque : {e['controle_risque']}")
    print(f"Portefeuille : {e['valeur_apres']:,.2f} $ (cash {e['cash']:,.2f} $, {e['quantite_detenue']} actions)")
    print(f"Blockchain : {len(chaine.chaine)} blocs")


if __name__ == "__main__":
    main()
