"""Agent 2 - Stratégie : transforme la prévision en signal BUY / SELL / HOLD et le justifie.

Règle "investi par défaut avec sortie de protection" (choisie sur la VALIDATION) :
- on reste investi dans l'action par défaut (une action a tendance à monter sur le long terme) ;
- on vend (SELL) seulement si DEUX conditions sont réunies :
    1. le modèle GRU/LSTM prévoit une baisse nettement plus forte que d'habitude ;
    2. la tendance est baissière (moyenne mobile 20 jours sous la moyenne mobile 50 jours) ;
- dès que ces deux conditions ne sont plus réunies, on rachète (BUY).
"""
import numpy as np


class AgentStrategie:
    nom = "agent_strategie"

    def __init__(self, previsions_validation, seuil_ecarts_types=1.0):
        # Le seuil est calculé sur la VALIDATION uniquement : aucune information du test.
        self.centre = float(np.mean(previsions_validation))
        self.seuil = float(np.std(previsions_validation) * seuil_ecarts_types)

    def decider(self, message_prevision, en_position=False, tendance_baissiere=True):
        """en_position : True si le portefeuille détient déjà des actions.
        tendance_baissiere : True si la moyenne mobile 20 jours est sous la 50 jours
        (calculées uniquement avec les prix passés)."""
        p = message_prevision["prevision_pct"]
        ecart = p - self.centre
        baisse_prevue = ecart < -self.seuil

        if baisse_prevue and tendance_baissiere:
            signal = "SELL" if en_position else "HOLD"
            raison = (f"Prévision {p:+.3f} % sous la normale ({self.centre:+.3f} %) de plus de "
                      f"{self.seuil:.3f} ET tendance baissière : on sort / on reste dehors")
        elif en_position:
            signal = "HOLD"
            raison = (f"Prévision {p:+.3f} % : pas de double signal de baisse, "
                      f"on garde la position")
        else:
            signal = "BUY"
            if baisse_prevue:
                raison = (f"Prévision {p:+.3f} % en baisse mais tendance haussière : "
                          f"on se réinvestit")
            else:
                raison = (f"Prévision {p:+.3f} % : pas de baisse forte prévue, "
                          f"on se réinvestit")
        return {"agent": self.nom, "index_jour": message_prevision["index_jour"],
                "prevision_pct": p, "signal": signal, "justification": raison}