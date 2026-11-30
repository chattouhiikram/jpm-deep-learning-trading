"""Blockchain pédagogique locale : enregistre chaque décision et chaque opération virtuelle.

Elle garantit que le registre n'a pas été modifié après coup (intégrité).
Elle ne garantit NI la rentabilité NI l'exactitude des prévisions.
"""
import hashlib
import json
import time
from pathlib import Path


class Bloc:
    def __init__(self, index, donnees, hash_precedent, horodatage=None, nonce=0):
        self.index = index
        self.horodatage = horodatage or time.strftime("%Y-%m-%d %H:%M:%S")
        self.donnees = donnees
        self.hash_precedent = hash_precedent
        self.nonce = nonce
        self.hash = self.calculer_hash()

    def contenu(self):
        return {"index": self.index, "horodatage": self.horodatage, "donnees": self.donnees,
                "hash_precedent": self.hash_precedent, "nonce": self.nonce}

    def calculer_hash(self):
        texte = json.dumps(self.contenu(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(texte.encode("utf-8")).hexdigest()

    def miner(self, difficulte):
        """Preuve de travail : on cherche un hash qui commence par `difficulte` zéros."""
        while not self.hash.startswith("0" * difficulte):
            self.nonce += 1
            self.hash = self.calculer_hash()

    def vers_dict(self):
        return {**self.contenu(), "hash": self.hash}


class Blockchain:
    def __init__(self, difficulte=2):
        self.difficulte = difficulte
        genese = Bloc(0, {"evenement": "GENESE", "message": "Registre du système d'investissement simulé"}, "0")
        genese.miner(difficulte)
        self.chaine = [genese]

    def dernier_bloc(self):
        return self.chaine[-1]

    def ajouter_bloc(self, donnees):
        bloc = Bloc(len(self.chaine), donnees, self.dernier_bloc().hash)
        bloc.miner(self.difficulte)
        self.chaine.append(bloc)
        return bloc

    def est_valide(self):
        """Retourne (True, message) si la chaîne est intacte, sinon (False, description du problème)."""
        for i, bloc in enumerate(self.chaine):
            if bloc.hash != bloc.calculer_hash():
                return False, f"Bloc {i} modifié : son hash ne correspond plus à son contenu"
            if not bloc.hash.startswith("0" * self.difficulte):
                return False, f"Bloc {i} : preuve de travail invalide"
            if i > 0 and bloc.hash_precedent != self.chaine[i - 1].hash:
                return False, f"Bloc {i} : lien cassé avec le bloc {i - 1}"
        return True, f"Blockchain valide ({len(self.chaine)} blocs)"

    def exporter(self, chemin):
        """Export JSON du registre (lecture seule pour le professeur)."""
        Path(chemin).parent.mkdir(parents=True, exist_ok=True)
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump({"difficulte": self.difficulte,
                       "blocs": [b.vers_dict() for b in self.chaine]}, f, ensure_ascii=False, indent=1)

    @classmethod
    def charger(cls, chemin):
        """Recharge un registre exporté, SANS recalculer les hash, pour pouvoir le vérifier."""
        with open(chemin, encoding="utf-8") as f:
            contenu = json.load(f)
        bc = cls.__new__(cls)
        bc.difficulte = contenu["difficulte"]
        bc.chaine = []
        for b in contenu["blocs"]:
            bloc = Bloc(b["index"], b["donnees"], b["hash_precedent"], b["horodatage"], b["nonce"])
            bloc.hash = b["hash"]          # on garde le hash enregistré
            bc.chaine.append(bloc)
        return bc
