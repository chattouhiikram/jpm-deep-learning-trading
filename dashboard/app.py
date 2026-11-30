"""Étape 9 - Tableau de bord Streamlit. Lancement : python -m streamlit run dashboard/app.py"""
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import pandas as pd
import streamlit as st
from config import config as C
from blockchain.blockchain import Blockchain

st.set_page_config(page_title="Investissement simulé - JPM", page_icon="📈", layout="wide")


def lire(nom, dates=None):
    chemin = C.RESULTATS / nom if not str(nom).startswith(str(C.DATA)) else Path(nom)
    return pd.read_csv(chemin, sep=";", parse_dates=dates)


fichiers = [
    "backtest_metriques.csv",
    "backtest_valeurs.csv",
    "journal_transactions.csv",
    "previsions_test.csv",
    "metriques_modeles.csv"
]
manquants = [f for f in fichiers if not (C.RESULTATS / f).exists()]
if manquants:
    st.error(f"Fichiers manquants dans results/ : {manquants}. Lance d'abord : python main.py")
    st.stop()

# ---------- En-tête ----------
st.title("📈 Système intelligent d'investissement simulé")
st.markdown(
    "**JPMorgan Chase (JPM)** · Deep Learning (GRU/LSTM) · 4 agents autonomes · blockchain locale  \n"
    "⚠️ *Investissement entièrement virtuel : aucune transaction réelle n'est effectuée.*"
)

metriques = lire("backtest_metriques.csv").set_index("Stratégie")
valeurs = lire("backtest_valeurs.csv", ["date"])
journal = lire("journal_transactions.csv", ["date"])
prev = lire("previsions_test.csv", ["date"])
modeles = lire("metriques_modeles.csv")
dl = metriques.loc["Deep Learning + agents"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Capital initial", f"{dl['Capital initial ($)']:,.0f} $")
c2.metric("Capital final", f"{dl['Capital final ($)']:,.0f} $", f"{dl['Rendement total (%)']:+.2f} %")
c3.metric("Profit net", f"{dl['Profit net ($)']:,.0f} $")
c4.metric("Max Drawdown", f"{dl['Maximum Drawdown (%)']:.1f} %")
c5.metric("Sharpe", f"{dl['Ratio de Sharpe']:.2f}")

onglets = st.tabs([
    "Données",
    "Prévisions",
    "Décisions des agents",
    "Portefeuille",
    "Comparaison",
    "Transactions",
    "Blockchain",
    "Trading quotidien"
])

with onglets[0]:
    donnees = pd.read_csv(C.FICHIER_DONNEES, sep=";")
    donnees["datetime"] = pd.to_datetime(donnees["datetime"])
    base = pd.read_csv(C.FICHIER_BASE, sep=";", parse_dates=["datetime"])
    donnees = donnees[donnees["datetime"] <= base["datetime"].max()]   # sans journée incomplète
    st.subheader("Données historiques journalières")
    st.write(f"{len(donnees)} jours de bourse, du {donnees['datetime'].min().date()} au {donnees['datetime'].max().date()}")
    st.write(f"Apprentissage (entraînement + validation) : jusqu'au {C.DATE_FIN_APPRENTISSAGE} · "
             f"trading simulé : du {base.loc[base.partie == 'test', 'datetime'].min().date()} "
             f"au {base.loc[base.partie == 'test', 'datetime'].max().date()}")
    st.line_chart(donnees.set_index("datetime")["close"], y_label="Prix de clôture ($)")
    st.dataframe(donnees.tail(20), width="stretch")

with onglets[1]:
    st.subheader("Rendements réels et prévus (période de test)")
    n = st.slider("Nombre de derniers jours affichés", 30, len(prev), min(200, len(prev)))
    st.line_chart(
        prev.tail(n).set_index("date")[["rendement_reel_pct", "prevision_pct"]],
        y_label="Rendement journalier (%)"
    )
    st.subheader("Erreurs de prévision (MAE / RMSE)")
    st.dataframe(modeles.round(4), width="stretch")
    if (C.RESULTATS / "05_reel_vs_prevu.png").exists():
        st.image(str(C.RESULTATS / "05_reel_vs_prevu.png"))

with onglets[2]:
    st.subheader("Signaux et décisions des 4 agents")
    st.write(journal["action"].value_counts().rename("nombre").to_frame())
    st.write(journal["decision_strategique"].value_counts().rename("signaux de l'agent stratégie").to_frame())
    st.dataframe(
        journal[[
            "date", "prevision_pct", "decision_strategique", "justification",
            "controle_risque", "action", "quantite", "prix"
        ]].tail(50),
        width="stretch"
    )

with onglets[3]:
    st.subheader("Évolution du portefeuille virtuel")
    st.line_chart(
        valeurs.set_index("date")[["Buy and Hold", "Moyennes mobiles", "Deep Learning + agents"]],
        y_label="Valeur ($)"
    )
    st.line_chart(journal.set_index("date")[["cash"]], y_label="Cash ($)")

with onglets[4]:
    if (C.RESULTATS / "reglage_seuil_validation.csv").exists():
        st.subheader("Réglage du seuil de l'agent stratégie (validation uniquement)")
        st.dataframe(lire("reglage_seuil_validation.csv"), width="stretch")
    st.subheader("Comparaison des stratégies (mêmes conditions)")
    st.dataframe(metriques.T, width="stretch")
    st.bar_chart(metriques["Rendement total (%)"])

with onglets[5]:
    st.subheader("Historique des transactions (BUY / SELL)")
    filtre = st.multiselect("Actions", ["BUY", "SELL", "HOLD"], default=["BUY", "SELL"])
    st.dataframe(journal[journal["action"].isin(filtre)], width="stretch")

with onglets[6]:
    st.subheader("État de la blockchain")
    if C.FICHIER_BLOCKCHAIN.exists():
        chaine = Blockchain.charger(C.FICHIER_BLOCKCHAIN)
        valide, message = chaine.est_valide()
        (st.success if valide else st.error)(message)
        dernier_h = chaine.dernier_bloc().hash
        st.write(f"Difficulté de minage : {chaine.difficulte} · dernier hash : `{dernier_h}`")
        blocs = pd.DataFrame([
            {
                "index": b.index,
                "date": b.donnees.get("date", ""),
                "action": b.donnees.get("action", b.donnees.get("evenement")),
                "hash_precedent": b.hash_precedent[:16] + "...",
                "hash": b.hash[:16] + "..."
            }
            for b in chaine.chaine[-30:]
        ])
        st.dataframe(blocs, width="stretch")
        st.download_button(
            "Télécharger le registre (JSON, lecture seule)",
            C.FICHIER_BLOCKCHAIN.read_bytes(),
            "blockchain_registre.json"
        )
        st.caption(
            "La blockchain garantit que le registre n'a pas été modifié ; "
            "elle ne garantit ni la rentabilité ni l'exactitude des prévisions."
        )
    else:
        st.warning("Registre introuvable : lance python main.py")
with onglets[7]:
    st.subheader("Trading simulé au jour le jour (GitHub Actions)")
    dossier_live = C.RESULTATS / "live"
    f_journal, f_etat = dossier_live / "journal_live.csv", dossier_live / "etat_portefeuille.json"
    if not (f_journal.exists() and f_etat.exists()):
        st.info("Aucun résultat quotidien pour l'instant. Tape  git pull  dans le terminal "
                "pour récupérer les résultats calculés chaque jour par GitHub.")
    else:
        import json
        etat = json.loads(f_etat.read_text(encoding="utf-8"))
        jl = pd.read_csv(f_journal, sep=";", parse_dates=["date"])
        valeur = etat.get("valeur", jl["valeur_apres"].iloc[-1])
        st.write(f"Démarré le {etat['date_debut']} avec {C.CAPITAL_INITIAL:,.0f} $ virtuels · "
                 f"dernier jour traité : {etat['dernier_jour_traite']} · {len(jl)} jour(s) de bourse")

        # Référence : 100 % investi dans JPM le jour du démarrage, sans rien faire ensuite
        prix_jpm = pd.read_csv(C.FICHIER_DONNEES, sep=";", parse_dates=["datetime"]).set_index("datetime")["close"]
        prix_debut = float(prix_jpm.loc[pd.Timestamp(etat["date_debut"])])
        jl["Buy and Hold"] = (C.CAPITAL_INITIAL * prix_jpm.reindex(jl["date"]).values / prix_debut).round(2)
        bh = float(jl["Buy and Hold"].iloc[-1])

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Valeur du portefeuille", f"{valeur:,.2f} $",
                  f"{(valeur / C.CAPITAL_INITIAL - 1) * 100:+.2f} %")
        d2.metric("Cash", f"{etat['cash']:,.2f} $")
        d3.metric("Actions détenues", f"{etat['quantite']}")
        d4.metric("Référence Buy and Hold", f"{bh:,.2f} $", f"{(bh / C.CAPITAL_INITIAL - 1) * 100:+.2f} %")

        derniere = jl.iloc[-1]
        st.markdown(f"**Dernière décision ({derniere['date'].date()}) : {derniere['action']}** "
                    f"({int(derniere['quantite'])} actions à {derniere['prix']:.2f} $)  \n"
                    f"{derniere['justification']}  \n*{derniere['controle_risque']}*")

        st.line_chart(jl.set_index("date")[["valeur_apres", "Buy and Hold"]]
                      .rename(columns={"valeur_apres": "Deep Learning + agents"}),
                      y_label="Valeur ($)")
        st.dataframe(jl[["date", "prevision_pct", "decision_strategique", "action", "quantite",
                         "prix", "valeur_apres", "cash", "quantite_detenue", "justification",
                         "controle_risque"]].iloc[::-1], width="stretch")

        chaine_live = Blockchain.charger(dossier_live / "blockchain_live.json")
        valide, message = chaine_live.est_valide()
        (st.success if valide else st.error)(f"Blockchain du trading quotidien : {message}")
        st.caption("Une décision par jour, prise après la clôture et exécutée au prix de clôture "
                   "(même règle que le backtest). Simulation uniquement : aucun argent réel.")
