"""Étapes 5 à 8 - Simulation multi-agents + blockchain + backtesting comparatif.

1. Réglage : le seuil de l'agent stratégie est choisi sur la VALIDATION (2019-2020)
   parmi SEUILS_CANDIDATS (meilleur ratio de Sharpe). Le test n'est jamais regardé.
2. Trading simulé : de 2021 jusqu'au dernier jour de bourse complet du fichier (TEST).

Toutes les stratégies sont testées dans les mêmes conditions :
même période, même capital, mêmes frais, même exposition maximale,
et toutes les positions sont soldées le dernier jour.
Une décision prise le jour t n'utilise que les informations connues à la clôture du jour t,
et elle est exécutée au prix de clôture du jour t.
"""
import sys
import math
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import config as C
from agents.agent_prevision import AgentPrevision
from agents.agent_strategie import AgentStrategie
from agents.agent_risques import AgentRisques
from agents.agent_execution import AgentExecution
from blockchain.blockchain import Blockchain
from simulation.portefeuille import Portefeuille


def choisir_modele():
    for nom in ["meilleur_modele_optimise.keras", "gru_journalier.keras"]:
        if (C.MODELS / nom).exists():
            print("Modèle utilisé par l'agent de prévision :", nom)
            return C.MODELS / nom
    raise SystemExit("Aucun modèle trouvé : lance d'abord src/modele.py")


def metriques(valeurs, portefeuille, nb_transactions, nom):
    v = np.asarray([C.CAPITAL_INITIAL] + list(valeurs), dtype=float)   # point de départ = capital initial
    r = np.diff(v) / v[:-1]
    n_jours = len(v) - 1
    sommet = np.maximum.accumulate(v)
    gains = portefeuille.trades_fermes
    return {
        "Stratégie": nom,
        "Capital initial ($)": round(v[0], 2),
        "Capital final ($)": round(v[-1], 2),
        "Profit net ($)": round(v[-1] - v[0], 2),
        "Rendement total (%)": round((v[-1] / v[0] - 1) * 100, 2),
        "Rendement annualisé (%)": round(((v[-1] / v[0]) ** (252 / n_jours) - 1) * 100, 2),
        "Maximum Drawdown (%)": round(((v - sommet) / sommet).min() * 100, 2),
        "Ratio de Sharpe": round(r.mean() / r.std() * math.sqrt(252), 3) if r.std() > 0 else 0.0,
        "Nombre de transactions": int(nb_transactions),
        "Taux de réussite (%)": round(100 * np.mean(np.array(gains) > 0), 1) if gains else float("nan"),
        "Frais totaux ($)": round(portefeuille.frais_totaux, 2),
    }


def quantite_max(pf, prix):
    budget = min(pf.cash - C.CASH_MINIMUM, C.EXPOSITION_MAX * pf.valeur(prix)) - pf.quantite * prix
    return max(0, math.floor(budget / (prix * (1 + C.FRAIS_TRANSACTION))))


def simuler_agents(base, agent1, partie, seuil_ecarts_types, chaine):
    """Fait tourner les 4 agents jour après jour sur une partie ('val' ou 'test')."""
    idx = agent1.indices(partie)
    prix = base["close"].values[idx]
    dates = base["datetime"].values[idx]
    # Moyennes mobiles 20 / 50 jours (calculées avec le passé seulement) pour la tendance
    mm_c = base["close"].rolling(C.MM_COURTE).mean().values[idx]
    mm_l = base["close"].rolling(C.MM_LONGUE).mean().values[idx]

    agent2 = AgentStrategie(agent1.previsions_validation(), seuil_ecarts_types)
    agent3 = AgentRisques(C.EXPOSITION_MAX, C.FRACTION_PAR_ACHAT, C.PERTE_MAX,
                          C.CASH_MINIMUM, C.FRAIS_TRANSACTION)
    pf = Portefeuille(C.CAPITAL_INITIAL, C.FRAIS_TRANSACTION)
    agent4 = AgentExecution(pf, chaine)

    valeurs, previsions = [], []
    for k in range(len(idx)):
        msg1 = agent1.predire(partie, k)                       # Agent 1 -> prévision
        msg2 = agent2.decider(msg1,                            # Agent 2 -> signal
                              en_position=pf.quantite > 0,
                              tendance_baissiere=mm_c[k] < mm_l[k])
        if k == len(idx) - 1 and pf.quantite > 0:              # dernier jour : on solde
            msg2.update(signal="SELL", justification="Clôture de fin de simulation")
        msg3 = agent3.evaluer(msg2, pf, prix[k])               # Agent 3 -> contrôle
        agent4.executer(msg3, dates[k], prix[k])               # Agent 4 -> exécution + blockchain
        valeurs.append(pf.valeur(prix[k]))
        previsions.append(msg1["prevision_pct"])
    journal = pd.DataFrame(agent4.journal)
    nb_tx = int((journal["action"] != "HOLD").sum())
    return valeurs, previsions, journal, pf, nb_tx, agent2


def main():
    base = pd.read_csv(C.FICHIER_BASE, sep=";", parse_dates=["datetime"])
    agent1 = AgentPrevision(choisir_modele(), C.FICHIER_FENETRES, C.MODELS / "scaler_y.pkl")

    # ---------- 1. Réglage du seuil sur la VALIDATION uniquement ----------
    print("\n=== RÉGLAGE DU SEUIL SUR LA VALIDATION ===")
    reglage = []
    for s in C.SEUILS_CANDIDATS:
        v, _, _, pf, nb, _ = simuler_agents(base, agent1, "val", s, Blockchain(0))
        m = metriques(v, pf, nb, f"seuil {s}")
        reglage.append({"seuil": s, "Rendement val (%)": m["Rendement total (%)"],
                        "Sharpe val": m["Ratio de Sharpe"]})
    reglage = pd.DataFrame(reglage)
    print(reglage.to_string(index=False))
    seuil = float(reglage.sort_values("Sharpe val", ascending=False).iloc[0]["seuil"])
    print(f"Seuil retenu (meilleur Sharpe sur la validation) : {seuil}")

    # ---------- 2. Trading simulé sur le TEST avec les 4 agents ----------
    chaine = Blockchain(C.DIFFICULTE_MINAGE)
    valeurs_agents, previsions, journal, pf_agents, nb_tx_agents, agent2 = \
        simuler_agents(base, agent1, "test", seuil, chaine)

    idx = agent1.indices("test")
    dates = base["datetime"].values[idx]
    prix = base["close"].values[idx]
    print(f"\nTrading simulé (TEST) : {str(dates[0])[:10]} -> {str(dates[-1])[:10]} ({len(idx)} jours)")
    print(f"Seuil de décision : centre {agent2.centre:+.4f} %, seuil ± {agent2.seuil:.4f} %")

    # ---------- Stratégie 1 : Buy and Hold ----------
    pf_bh = Portefeuille(C.CAPITAL_INITIAL, C.FRAIS_TRANSACTION)
    valeurs_bh = []
    for k in range(len(idx)):
        if k == 0:
            pf_bh.acheter(quantite_max(pf_bh, prix[k]), prix[k])
        if k == len(idx) - 1:
            pf_bh.vendre(pf_bh.quantite, prix[k])
        valeurs_bh.append(pf_bh.valeur(prix[k]))

    # ---------- Stratégie 2 : moyennes mobiles 20 / 50 jours ----------
    mm_c = base["close"].rolling(C.MM_COURTE).mean().values[idx]   # calculées avec le passé seulement
    mm_l = base["close"].rolling(C.MM_LONGUE).mean().values[idx]
    pf_mm = Portefeuille(C.CAPITAL_INITIAL, C.FRAIS_TRANSACTION)
    valeurs_mm, nb_tx_mm = [], 0
    for k in range(len(idx)):
        haussier = mm_c[k] > mm_l[k]
        if k == len(idx) - 1:
            if pf_mm.quantite > 0:
                pf_mm.vendre(pf_mm.quantite, prix[k]); nb_tx_mm += 1
        elif haussier and pf_mm.quantite == 0:
            q = quantite_max(pf_mm, prix[k])
            if q > 0:
                pf_mm.acheter(q, prix[k]); nb_tx_mm += 1
        elif not haussier and pf_mm.quantite > 0:
            pf_mm.vendre(pf_mm.quantite, prix[k]); nb_tx_mm += 1
        valeurs_mm.append(pf_mm.valeur(prix[k]))

    # ---------- Résultats ----------
    tableau = pd.DataFrame([
        metriques(valeurs_bh, pf_bh, 2, "Buy and Hold"),
        metriques(valeurs_mm, pf_mm, nb_tx_mm, f"Moyennes mobiles {C.MM_COURTE}/{C.MM_LONGUE}"),
        metriques(valeurs_agents, pf_agents, nb_tx_agents, "Deep Learning + agents"),
    ])
    print("\n=== COMPARAISON DES STRATÉGIES (trading simulé, période de test) ===")
    print(tableau.set_index("Stratégie").T.to_string())

    valide, message = chaine.est_valide()
    print("\nBlockchain :", message)
    coherent = len(journal) == len(chaine.chaine) - 1 and all(
        journal["hash"].values == [b.hash for b in chaine.chaine[1:]])
    print("Journal des transactions cohérent avec la blockchain :", coherent)

    # ---------- Sauvegardes ----------
    C.RESULTATS.mkdir(exist_ok=True)
    reglage.to_csv(C.RESULTATS / "reglage_seuil_validation.csv", sep=";", index=False)
    tableau.to_csv(C.RESULTATS / "backtest_metriques.csv", sep=";", index=False)
    journal.to_csv(C.RESULTATS / "journal_transactions.csv", sep=";", index=False)
    pd.DataFrame({"date": pd.to_datetime(dates), "prix": prix,
                  "Buy and Hold": valeurs_bh, "Moyennes mobiles": valeurs_mm,
                  "Deep Learning + agents": valeurs_agents}).to_csv(
        C.RESULTATS / "backtest_valeurs.csv", sep=";", index=False)
    pd.DataFrame({"date": pd.to_datetime(dates),
                  "rendement_reel_pct": base["cible"].values[idx] * 100,
                  "prevision_pct": previsions}).to_csv(C.RESULTATS / "previsions_test.csv", sep=";", index=False)
    chaine.exporter(C.FICHIER_BLOCKCHAIN)

    plt.figure(figsize=(12, 5))
    for nom, v in [("Buy and Hold", valeurs_bh), ("Moyennes mobiles", valeurs_mm),
                   ("Deep Learning + agents", valeurs_agents)]:
        plt.plot(pd.to_datetime(dates), v, linewidth=1.6, label=nom)
    plt.axhline(C.CAPITAL_INITIAL, color="grey", linestyle="--", linewidth=1)
    plt.title("Évolution du portefeuille virtuel - trading simulé depuis 2021")
    plt.ylabel("Valeur ($ virtuels)"); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(C.RESULTATS / "07_evolution_portefeuilles.png", dpi=150); plt.close()

    print("\nFichiers créés dans results/ : backtest_metriques.csv, journal_transactions.csv,")
    print("backtest_valeurs.csv, previsions_test.csv, reglage_seuil_validation.csv,")
    print("blockchain_registre.json, 07_evolution_portefeuilles.png")


if __name__ == "__main__":
    main()