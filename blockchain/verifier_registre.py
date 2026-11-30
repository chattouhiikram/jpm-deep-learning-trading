"""Outil de consultation en LECTURE SEULE du registre blockchain (pour le professeur).

Usage :  python blockchain/verifier_registre.py
         python blockchain/verifier_registre.py --fraude   (démonstration d'une modification détectée)
"""
import sys
import copy
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from config import config as C
from blockchain.blockchain import Blockchain

chaine = Blockchain.charger(C.FICHIER_BLOCKCHAIN)
valide, message = chaine.est_valide()
print("Registre :", C.FICHIER_BLOCKCHAIN)
print("Nombre de blocs :", len(chaine.chaine))
print("Résultat de la vérification :", message)

operations = [b for b in chaine.chaine[1:] if b.donnees["action"] != "HOLD"]
print(f"\nOpérations BUY/SELL enregistrées : {len(operations)} (5 premières)")
for b in operations[:5]:
    d = b.donnees
    print(f"  bloc {b.index:4d} | {d['date']} | {d['action']:4s} {d['quantite']:4d} x {d['prix']:.2f} $ "
          f"| frais {d['frais']:.2f} | hash {b.hash[:16]}...")

if "--fraude" in sys.argv:
    print("\n=== DÉMONSTRATION : quelqu'un modifie le prix d'une opération ===")
    copie = copy.deepcopy(chaine)
    cible = operations[0] if operations else copie.chaine[1]
    copie.chaine[cible.index].donnees["prix"] = 1.0
    print("Vérification après modification :", copie.est_valide()[1])
