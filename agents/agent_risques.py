"""Agent 3 - Gestion des risques : autorise, réduit ou refuse chaque opération,
et déclenche une vente forcée (stop-loss) si la perte maximale est atteinte."""
import math


class AgentRisques:
    nom = "agent_risques"

    def __init__(self, exposition_max, fraction_par_achat, perte_max, cash_minimum, taux_frais,
                 jours_pause=20):
        self.jours_pause = jours_pause      # durée du "coupe-circuit" après une perte trop forte
        self.pause_restante = 0
        self.exposition_max = exposition_max
        self.fraction_par_achat = fraction_par_achat
        self.perte_max = perte_max
        self.cash_minimum = cash_minimum
        self.taux_frais = taux_frais
        self.plus_haut = None

    def evaluer(self, decision, portefeuille, prix):
        valeur = portefeuille.valeur(prix)
        self.plus_haut = valeur if self.plus_haut is None else max(self.plus_haut, valeur)
        perte_depuis_sommet = 1 - valeur / self.plus_haut
        reponse = {"agent": self.nom, **decision, "autorise": False, "quantite": 0}

        # ---------- Stop-loss / coupe-circuit ----------
        # Si la perte depuis le sommet dépasse la limite : on VEND toute la position
        # (vente forcée), puis les achats sont bloqués pendant `jours_pause` jours.
        # À la fin de la pause, le sommet de référence est remis à la valeur actuelle.
        if self.pause_restante > 0:
            self.pause_restante -= 1
            if self.pause_restante == 0:
                self.plus_haut = valeur
                perte_depuis_sommet = 0.0
        elif perte_depuis_sommet >= self.perte_max:
            self.pause_restante = self.jours_pause
            if portefeuille.quantite > 0:
                reponse.update(signal="SELL", autorise=True, quantite=portefeuille.quantite,
                               motif_risque=(f"STOP-LOSS : perte de {perte_depuis_sommet:.1%} depuis le sommet "
                                             f"(limite {self.perte_max:.0%}), vente forcée de "
                                             f"{portefeuille.quantite} actions et pause de {self.jours_pause} jours"))
                return reponse

        if decision["signal"] == "BUY":
            if self.pause_restante > 0:
                reponse["motif_risque"] = (f"Achat refusé : coupe-circuit actif après une perte de plus de "
                                           f"{self.perte_max:.0%}, pause encore {self.pause_restante} jours")
                return reponse
            budget_cash = max(0.0, (portefeuille.cash - self.cash_minimum) * self.fraction_par_achat)
            budget_expo = max(0.0, self.exposition_max * valeur - portefeuille.quantite * prix)
            budget = min(budget_cash, budget_expo)
            qte = math.floor(budget / (prix * (1 + self.taux_frais)))
            if qte <= 0:
                reponse["motif_risque"] = "Achat refusé : limite d'exposition atteinte ou cash insuffisant"
                return reponse
            reponse.update(autorise=True, quantite=qte,
                           motif_risque=f"Achat autorisé : {qte} actions (budget {budget:.2f} $)")
        elif decision["signal"] == "SELL":
            if portefeuille.quantite == 0:
                reponse["motif_risque"] = "Vente impossible : aucune action détenue"
                return reponse
            reponse.update(autorise=True, quantite=portefeuille.quantite,
                           motif_risque=f"Vente autorisée : {portefeuille.quantite} actions")
        else:
            reponse["motif_risque"] = "HOLD : aucune opération"
        return reponse