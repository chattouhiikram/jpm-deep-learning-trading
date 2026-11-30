"""Étape 10 - Tests automatiques.   Lancement :  python -m pytest -v"""
import copy
import numpy as np
import pandas as pd
import joblib
import pytest

from config import config as C
from blockchain.blockchain import Blockchain
from simulation.portefeuille import Portefeuille
from agents.agent_strategie import AgentStrategie
from agents.agent_risques import AgentRisques
from agents.agent_execution import AgentExecution


# ---------- Données et prétraitement ----------
def test_chargement_donnees():
    df = pd.read_csv(C.FICHIER_DONNEES, sep=";")
    assert list(df.columns) == ["datetime", "open", "high", "low", "close", "volume"]
    assert len(df) > 1000
    assert df.isna().sum().sum() == 0
    assert df["datetime"].is_unique


def test_pretraitement_sans_fuite():
    base = pd.read_csv(C.FICHIER_BASE, sep=";", parse_dates=["datetime"])
    f = np.load(C.FICHIER_FENETRES)
    # chronologie : train < val < test
    fin = {p: base.loc[f[f"idx_{p}"], "datetime"] for p in ["train", "val", "test"]}
    assert fin["train"].max() < fin["val"].min() and fin["val"].max() < fin["test"].min()
    # le normaliseur a été ajusté sur le train uniquement
    scaler_x = joblib.load(C.MODELS / "scaler_x.pkl")
    train = base[(base["partie"] == "train") & ~base["purge"]]
    assert np.allclose(scaler_x.mean_, train[list(scaler_x.feature_names_in_)].mean().values)
    # la cible est le rendement du lendemain
    i = f["idx_test"][0]
    assert np.isclose(base.loc[i, "cible"], base.loc[i + 1, "rendement"])
    assert f["X_train"].shape[1:] == f["X_test"].shape[1:]


def test_modele_predit():
    from tensorflow import keras
    f = np.load(C.FICHIER_FENETRES)
    chemin = C.MODELS / ("meilleur_modele_optimise.keras" if (C.MODELS / "meilleur_modele_optimise.keras").exists()
                         else "gru_journalier.keras")
    p = keras.models.load_model(chemin).predict(f["X_test"][:5], verbose=0)
    assert p.shape == (5, 1) and np.all(np.isfinite(p))


# ---------- Portefeuille ----------
def test_achat_vente_et_frais():
    pf = Portefeuille(10_000, 0.001)
    frais = pf.acheter(10, 100)
    assert frais == pytest.approx(1.0)
    assert pf.cash == pytest.approx(10_000 - 1000 - 1)
    assert pf.quantite == 10
    pf.vendre(10, 110)
    assert pf.quantite == 0
    assert pf.cash == pytest.approx(10_000 - 1001 + 1100 - 1.1)
    assert pf.frais_totaux == pytest.approx(2.1)
    assert pf.trades_fermes[0] > 0


def test_gestion_du_capital():
    pf = Portefeuille(1_000, 0.001)
    with pytest.raises(ValueError):
        pf.acheter(100, 100)          # 10 000 $ > 1 000 $ disponibles
    with pytest.raises(ValueError):
        pf.vendre(1, 100)             # rien à vendre


# ---------- Agents ----------
def test_agent_strategie():
    a = AgentStrategie(np.array([-0.1, 0.0, 0.1]), 0.5)
    assert a.decider({"prevision_pct": 1.0, "index_jour": 0})["signal"] == "BUY"
    assert a.decider({"prevision_pct": -1.0, "index_jour": 0})["signal"] == "SELL"
    d = a.decider({"prevision_pct": 0.0, "index_jour": 0})
    assert d["signal"] == "HOLD" and d["justification"]


def test_agent_risques_limites():
    r = AgentRisques(0.95, 0.5, 0.2, 100, 0.001)
    pf = Portefeuille(10_000, 0.001)
    ok = r.evaluer({"signal": "BUY", "prevision_pct": 1, "index_jour": 0}, pf, 100)
    assert ok["autorise"] and ok["quantite"] * 100 <= 0.5 * (10_000 - 100)
    refus = r.evaluer({"signal": "SELL", "prevision_pct": -1, "index_jour": 0}, pf, 100)
    assert not refus["autorise"]                       # rien à vendre
    r.plus_haut = 20_000                               # perte de 50 % depuis le sommet
    bloque = r.evaluer({"signal": "BUY", "prevision_pct": 1, "index_jour": 0}, pf, 100)
    assert not bloque["autorise"]


def test_communication_entre_agents():
    pf, bc = Portefeuille(10_000, 0.001), Blockchain(1)
    strat = AgentStrategie(np.array([-0.1, 0.1]), 0.5)
    risques = AgentRisques(0.95, 0.5, 0.2, 100, 0.001)
    execu = AgentExecution(pf, bc)
    msg = {"agent": "agent_prevision", "index_jour": 0, "prevision_pct": 2.0}
    evt = execu.executer(risques.evaluer(strat.decider(msg), pf, 50), "2024-01-02", 50)
    assert evt["action"] == "BUY" and pf.quantite > 0
    assert len(bc.chaine) == 2 and bc.chaine[1].donnees["action"] == "BUY"


# ---------- Blockchain ----------
def test_blockchain_creation_et_validite():
    bc = Blockchain(2)
    bc.ajouter_bloc({"action": "BUY", "prix": 100})
    bc.ajouter_bloc({"action": "SELL", "prix": 110})
    assert len(bc.chaine) == 3
    assert bc.chaine[2].hash_precedent == bc.chaine[1].hash
    assert bc.est_valide()[0]


def test_blockchain_detecte_fraude():
    bc = Blockchain(2)
    bc.ajouter_bloc({"action": "BUY", "prix": 100})
    falsifiee = copy.deepcopy(bc)
    falsifiee.chaine[1].donnees["prix"] = 1
    assert not falsifiee.est_valide()[0]


def test_registre_exporte_valide_et_coherent():
    chaine = Blockchain.charger(C.FICHIER_BLOCKCHAIN)
    assert chaine.est_valide()[0]
    journal = pd.read_csv(C.RESULTATS / "journal_transactions.csv", sep=";")
    assert len(journal) == len(chaine.chaine) - 1
    assert list(journal["hash"]) == [b.hash for b in chaine.chaine[1:]]


def test_simulation_coherente():
    j = pd.read_csv(C.RESULTATS / "journal_transactions.csv", sep=";")
    assert (j["cash"] >= 0).all() and (j["quantite_detenue"] >= 0).all()
    assert j["quantite_detenue"].iloc[-1] == 0           # position soldée à la fin
    m = pd.read_csv(C.RESULTATS / "backtest_metriques.csv", sep=";")
    assert (m["Capital initial ($)"] == C.CAPITAL_INITIAL).all()


# ---------- Tableau de bord ----------
def test_dashboard_demarre():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(C.RACINE / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception