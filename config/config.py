"""Paramètres centraux du projet : on les modifie ici, et tout le projet suit."""
from pathlib import Path

# ---------- Chemins ----------
RACINE = Path(__file__).resolve().parent.parent
DATA = RACINE / "data"
MODELS = RACINE / "models"
RESULTATS = RACINE / "results"
FICHIER_DONNEES = DATA / "JPM_journalier_complet.csv"
FICHIER_BASE = DATA / "base_preparee.csv"
FICHIER_FENETRES = DATA / "fenetres.npz"
FICHIER_BLOCKCHAIN = RESULTATS / "blockchain_registre.json"

# ---------- Découpage chronologique ----------
# Tout ce qui est <= DATE_FIN_APPRENTISSAGE sert à construire le modèle :
#   - entraînement (train) : les premiers 85 % de cette période
#   - validation (val)     : les derniers 15 % de cette période
# Tout ce qui est APRÈS cette date sert au trading simulé (test).
DATE_FIN_APPRENTISSAGE = "2020-12-31"
PART_VALIDATION = 0.15

# ---------- Portefeuille virtuel (AUCUN argent réel) ----------
CAPITAL_INITIAL = 10_000.0        # dollars virtuels
FRAIS_TRANSACTION = 0.001         # 0,1 % du montant de chaque achat ou vente

# ---------- Agent de stratégie ----------
# Règle "investi par défaut" : on vend seulement si la prévision passe sous -SEUIL
# ET que la tendance est baissière (MM20 < MM50) ; sinon on reste / on se réinvestit.
# Le seuil est exprimé en écarts-types des prévisions du modèle sur la VALIDATION.
# Le backtest essaie chaque seuil de la liste sur la VALIDATION et garde celui qui a
# le meilleur ratio de Sharpe ; ce seuil est ensuite utilisé tel quel sur le test.
SEUILS_CANDIDATS = [0.5, 1.0, 1.6]

# ---------- Agent de gestion des risques ----------
EXPOSITION_MAX = 0.95             # au plus 95 % du portefeuille investi dans l'action
FRACTION_PAR_ACHAT = 0.95         # un achat utilise au plus 95 % du cash disponible
PERTE_MAX = 0.25                  # si le portefeuille perd 25 % depuis son plus haut :
                                  # vente forcée de toute la position (stop-loss)
                                  # puis achats bloqués pendant 20 jours
CASH_MINIMUM = 100.0              # on garde toujours au moins 100 $ de cash

# ---------- Blockchain ----------
DIFFICULTE_MINAGE = 2             # nombre de zéros exigés au début du hash (preuve de travail)

# ---------- Stratégie de référence moyennes mobiles ----------
MM_COURTE = 20
MM_LONGUE = 50