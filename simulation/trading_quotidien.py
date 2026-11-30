"""Trading simulé au jour le jour (paper trading) - AUCUN argent réel.

À lancer une fois par jour, après la clôture de Wall Street, APRÈS
src/telecharger_jpm_journalier.py (qui ajoute le dernier jour de bourse terminé).

Ce que fait le script :
1. Recalcule les variables du modèle sur toutes les données (même calcul que src/pretraitement.py).
2. Agent 1 : le modèle enregistré (pas de réentraînement) prévoit le rendement du prochain jour.
3. Agent 2 : décision BUY / SELL / HOLD (même règle et même seuil que le backtest).
4. Agent 3 : contrôle des risques.
5. Agent 4 : exécution virtuelle au prix de clôture du jour + bloc ajouté à la blockchain.
6. Sauvegarde l'état du portefeuille pour le lendemain.

Le portefeuille démarre avec CAPITAL_INITIAL au premier lancement, puis il continue
d'un jour à l'autre grâce au fichier results/live/etat_portefeuille.json.
Si le dernier jour des données a déjà été traité, le script ne fait rien.
"""
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np
import pandas as pd
import joblib

from config import config as C
from agents.agent_prevision import AgentPrevision
from agents.agent_strategie import AgentStrategie
from agents.agent_risques import AgentRisques
from agents.agent_execution import AgentExecution
from blockchain.blockchain import Blockchain
from simulation.portefeuille import Portefeuille

DOSSIER_LIVE = C.RESULTATS / "live"
FICHIER_ETAT = DOSSIER_LIVE / "etat_portefeuille.json"
FICHIER_JOURNAL = DOSSIER_LIVE / "journal_live.csv"
FICHIER_CHAINE = DOSSIER_LIVE / "blockchain_live.json"

TAILLE_FENETRE = 30
COLONNES_ENTREE = ["rendement", "amplitude", "log_volume", "ecart_ma20",
                   "ecart_ma50", "volatilite_21j", "rsi_14"]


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


def main():
    # ---------- 1. Données et variables ----------
    df = pd.read_csv(C.FICHIER_DONNEES, sep=";")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates(subset="datetime").reset_index(drop=True)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    df = variables(df)
    df = df[np.isfinite(df[COLONNES_ENTREE]).all(axis=1)].reset_index(drop=True)

    jour = df["datetime"].iloc[-1]
    prix = float(df["close"].iloc[-1])

    # ---------- 2. État du portefeuille (ou démarrage) ----------
    DOSSIER_LIVE.mkdir(parents=True, exist_ok=True)
    if FICHIER_ETAT.exists():
        etat = json.loads(FICHIER_ETAT.read_text(encoding="utf-8"))
    else:
        etat = {"date_debut": str(jour.date()), "dernier_jour_traite": None,
                "cash": C.CAPITAL_INITIAL, "quantite": 0, "prix_moyen_achat": 0.0,
                "frais_totaux": 0.0, "trades_fermes": [], "plus_haut": None, "pause_restante": 0}
        print(f"Premier lancement : portefeuille virtuel de {C.CAPITAL_INITIAL:,.0f} $")

    if etat["dernier_jour_traite"] and pd.Timestamp(etat["dernier_jour_traite"]) >= jour:
        print(f"Le {jour.date()} a déjà été traité : rien à faire (pas de nouveau jour de bourse).")
        return

    pf = Portefeuille(C.CAPITAL_INITIAL, C.FRAIS_TRANSACTION)
    pf.cash, pf.quantite = etat["cash"], etat["quantite"]
    pf.prix_moyen_achat, pf.frais_totaux = etat["prix_moyen_achat"], etat["frais_totaux"]
    pf.trades_fermes = list(etat["trades_fermes"])

    # ---------- 3. Agent 1 : prévision sur les 30 derniers jours ----------
    scaler_x = joblib.load(C.MODELS / "scaler_x.pkl")
    agent1 = AgentPrevision(choisir_modele(), C.FICHIER_FENETRES, C.MODELS / "scaler_y.pkl")
    fenetre = scaler_x.transform(df[COLONNES_ENTREE].iloc[-TAILLE_FENETRE:]).astype("float32")
    p = agent1.modele.predict(fenetre[np.newaxis], verbose=0)
    prevision = float(agent1.scaler_y.inverse_transform(p.reshape(-1, 1)).ravel()[0] * 100)
    msg1 = {"agent": agent1.nom, "index_jour": int(len(df) - 1), "prevision_pct": prevision}

    # ---------- 4. Agent 2 : stratégie ----------
    mm_c = df["close"].rolling(C.MM_COURTE).mean().iloc[-1]
    mm_l = df["close"].rolling(C.MM_LONGUE).mean().iloc[-1]
    agent2 = AgentStrategie(agent1.previsions_validation(), seuil_retenu())
    msg2 = agent2.decider(msg1, en_position=pf.quantite > 0, tendance_baissiere=mm_c < mm_l)

    # ---------- 5. Agent 3 : risques (avec sa mémoire des jours précédents) ----------
    agent3 = AgentRisques(C.EXPOSITION_MAX, C.FRACTION_PAR_ACHAT, C.PERTE_MAX,
                          C.CASH_MINIMUM, C.FRAIS_TRANSACTION)
    agent3.plus_haut, agent3.pause_restante = etat["plus_haut"], etat["pause_restante"]
    msg3 = agent3.evaluer(msg2, pf, prix)

    # ---------- 6. Agent 4 : exécution + blockchain ----------
    if FICHIER_CHAINE.exists():
        chaine = Blockchain.charger(FICHIER_CHAINE)
        valide, message = chaine.est_valide()
        if not valide:
            raise SystemExit(f"Blockchain du trading quotidien corrompue : {message}. Arrêt.")
    else:
        chaine = Blockchain(C.DIFFICULTE_MINAGE)
    agent4 = AgentExecution(pf, chaine)
    agent4.executer(msg3, jour, prix)
    ligne = pd.DataFrame(agent4.journal)

    # ---------- 7. Sauvegardes ----------
    ligne.to_csv(FICHIER_JOURNAL, sep=";", index=False, mode="a", header=not FICHIER_JOURNAL.exists())
    chaine.exporter(FICHIER_CHAINE)
    etat.update(dernier_jour_traite=str(jour.date()), cash=pf.cash, quantite=int(pf.quantite),
                prix_moyen_achat=pf.prix_moyen_achat, frais_totaux=pf.frais_totaux,
                trades_fermes=pf.trades_fermes, plus_haut=agent3.plus_haut,
                pause_restante=agent3.pause_restante,
                valeur=round(pf.valeur(prix), 2), dernier_prix=prix)
    FICHIER_ETAT.write_text(json.dumps(etat, indent=1, ensure_ascii=False), encoding="utf-8")

    e = agent4.journal[-1]
    print(f"Jour traité : {jour.date()} | prix de clôture {prix:.2f} $")
    print(f"Prévision du prochain rendement : {prevision:+.3f} %")
    print(f"Décision : {msg2['signal']} -> action exécutée : {e['action']} ({e['quantite']} actions)")
    print(f"Contrôle risque : {e['controle_risque']}")
    print(f"Portefeuille : {e['valeur_apres']:,.2f} $ (cash {e['cash']:,.2f} $, {e['quantite_detenue']} actions)")
    print(f"Blockchain : {len(chaine.chaine)} blocs -> {FICHIER_CHAINE.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
