"""Portefeuille virtuel : cash, quantité détenue, achats, ventes, frais. Aucun argent réel."""


class Portefeuille:
    def __init__(self, capital_initial, taux_frais):
        self.capital_initial = capital_initial
        self.cash = capital_initial
        self.quantite = 0
        self.taux_frais = taux_frais
        self.frais_totaux = 0.0
        self.prix_moyen_achat = 0.0
        self.trades_fermes = []          # gain de chaque aller-retour (achat puis vente)

    def valeur(self, prix):
        return self.cash + self.quantite * prix

    def exposition(self, prix):
        v = self.valeur(prix)
        return 0.0 if v == 0 else self.quantite * prix / v

    def acheter(self, quantite, prix):
        if quantite <= 0:
            return 0.0
        montant = quantite * prix
        frais = montant * self.taux_frais
        if montant + frais > self.cash + 1e-9:
            raise ValueError("Cash insuffisant pour cet achat")
        cout_total_avant = self.prix_moyen_achat * self.quantite
        self.cash -= montant + frais
        self.quantite += quantite
        self.prix_moyen_achat = (cout_total_avant + montant + frais) / self.quantite
        self.frais_totaux += frais
        return frais

    def vendre(self, quantite, prix):
        if quantite <= 0:
            return 0.0
        if quantite > self.quantite:
            raise ValueError("Impossible de vendre plus que la quantité détenue")
        montant = quantite * prix
        frais = montant * self.taux_frais
        gain = montant - frais - self.prix_moyen_achat * quantite
        self.trades_fermes.append(gain)
        self.cash += montant - frais
        self.quantite -= quantite
        if self.quantite == 0:
            self.prix_moyen_achat = 0.0
        self.frais_totaux += frais
        return frais
