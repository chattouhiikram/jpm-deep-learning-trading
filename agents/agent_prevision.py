"""Agent 1 - Prévision : utilise le modèle GRU/LSTM et transmet le rendement prévu."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import joblib
from tensorflow import keras


class AgentPrevision:
    nom = "agent_prevision"

    def __init__(self, chemin_modele, chemin_fenetres, chemin_scaler_y):
        self.modele = keras.models.load_model(chemin_modele)
        self.scaler_y = joblib.load(chemin_scaler_y)
        self.fenetres = np.load(chemin_fenetres)
        self._cache = {}

    def _previsions(self, partie):
        """Prévisions (en %) pour chaque jour d'une partie. Chaque fenêtre ne contient
        que les 30 jours PASSÉS : calculer toutes les prévisions d'un coup est donc
        équivalent à les calculer jour après jour, en beaucoup plus rapide."""
        if partie not in self._cache:
            p = self.modele.predict(self.fenetres[f"X_{partie}"], verbose=0)
            self._cache[partie] = self.scaler_y.inverse_transform(p.reshape(-1, 1)).ravel() * 100
        return self._cache[partie]

    def previsions_validation(self):
        return self._previsions("val")

    def indices(self, partie):
        return self.fenetres[f"idx_{partie}"]

    def predire(self, partie, position):
        """Message envoyé aux autres agents pour le jour n° `position` de la partie."""
        return {"agent": self.nom,
                "index_jour": int(self.indices(partie)[position]),
                "prevision_pct": float(self._previsions(partie)[position])}
