"""Agent 4 - Exécution et traçabilité : exécute l'opération virtuelle, met à jour le
portefeuille et enregistre l'événement dans la blockchain."""


class AgentExecution:
    nom = "agent_execution"

    def __init__(self, portefeuille, blockchain):
        self.portefeuille = portefeuille
        self.blockchain = blockchain
        self.journal = []

    def executer(self, decision_validee, date, prix):
        pf = self.portefeuille
        valeur_avant = pf.valeur(prix)
        action, frais, qte = "HOLD", 0.0, 0
        if decision_validee["autorise"]:
            qte = decision_validee["quantite"]
            if decision_validee["signal"] == "BUY":
                frais = pf.acheter(qte, prix)
                action = "BUY"
            elif decision_validee["signal"] == "SELL":
                frais = pf.vendre(qte, prix)
                action = "SELL"
        evenement = {
            "date": str(date)[:10],
            "agent": self.nom,
            "prevision_pct": round(decision_validee["prevision_pct"], 5),
            "decision_strategique": decision_validee["signal"],
            "justification": decision_validee["justification"],
            "controle_risque": decision_validee.get("motif_risque", ""),
            "action": action,
            "quantite": int(qte),
            "prix": round(float(prix), 4),
            "frais": round(float(frais), 4),
            "valeur_avant": round(float(valeur_avant), 2),
            "valeur_apres": round(float(pf.valeur(prix)), 2),
            "cash": round(float(pf.cash), 2),
            "quantite_detenue": int(pf.quantite),
        }
        bloc = self.blockchain.ajouter_bloc(evenement)
        self.journal.append({**evenement, "bloc": bloc.index, "hash": bloc.hash})
        return evenement
