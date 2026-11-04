"""
generer_graphiques_modeles.py
-----------------------------
Script de génération des deux graphiques officiels TMPE :
1. mae_3_centres.png : Courbes des MAE des 3 centres (Horaire et Journalier).
2. intervalles_confiance_3_centres.png : Intervalles d'incertitude 95 % centrés sur 0 pour les 3 centres.

Usage :
    python generer_graphiques_modeles.py
"""

from __future__ import annotations

import sys
from pathlib import Path

DOSSIER_REPO = Path(__file__).resolve().parent
if str(DOSSIER_REPO) not in sys.path:
    sys.path.insert(0, str(DOSSIER_REPO))

from evaluer_modeles_cv import main

if __name__ == "__main__":
    main()
