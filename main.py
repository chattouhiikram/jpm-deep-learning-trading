"""Lance toute la chaîne du projet dans l'ordre.

    python main.py              -> prétraitement + modèles + backtest (avec agents et blockchain)
    python main.py --complet    -> idem + recherche d'hyperparamètres (plus long)
"""
import subprocess
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
etapes = [("Prétraitement", "src/pretraitement.py"),
          ("Modèles GRU et LSTM", "src/modele.py")]
if "--complet" in sys.argv:
    etapes.append(("Optimisation des hyperparamètres", "src/optimisation.py"))
etapes.append(("Simulation multi-agents, blockchain et backtest", "simulation/backtest.py"))

for nom, script in etapes:
    print(f"\n{'=' * 60}\n>>> {nom} ({script})\n{'=' * 60}", flush=True)
    if subprocess.run([sys.executable, str(RACINE / script)], cwd=RACINE).returncode != 0:
        sys.exit(f"Erreur pendant : {nom}. Corrige l'erreur ci-dessus puis relance.")

print("\nTout est terminé. Tableau de bord :  python -m streamlit run dashboard/app.py")
