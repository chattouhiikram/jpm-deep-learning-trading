# Système intelligent d'investissement simulé - JPMorgan Chase (JPM)

Projet Deep Learning GSTR S3 : prévision du rendement journalier de JPM avec un GRU/LSTM,
4 agents autonomes (prévision, stratégie, risques, exécution), portefeuille virtuel,
blockchain locale et tableau de bord Streamlit. **Aucune transaction réelle.**

## Installation
    python -m pip install -r requirements.txt

## Exécution
    python src/telecharger_jpm_journalier.py   # données journalières JPM (Yahoo Finance, gratuit)
    python src/exploration.py                  # étape 1 : analyse des données
    python main.py --complet                   # prétraitement, modèles, optimisation, backtest
    python -m pytest -v                        # tests
    python -m streamlit run dashboard/app.py   # tableau de bord
    python blockchain/verifier_registre.py     # consultation du registre (lecture seule)

## Structure
- data/ : données brutes et préparées
- src/ : téléchargement, exploration, prétraitement, modèles, optimisation
- models/ : modèles entraînés et normaliseurs
- agents/ : les 4 agents
- simulation/ : portefeuille virtuel et backtest
- blockchain/ : blockchain et vérification du registre
- dashboard/ : application Streamlit
- results/ : graphiques, métriques, journal, registre JSON
- tests/ : tests Pytest
- config/ : paramètres (capital, frais, seuils, limites de risque)
