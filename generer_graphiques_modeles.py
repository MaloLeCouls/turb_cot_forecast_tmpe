"""
generer_graphiques_modeles.py
-----------------------------
Script d'évaluation et de génération des graphiques de performance des modèles TMPE :
1. Graphiques individuels par centre : MAE et corridor d'incertitude 95 % (Horaire H+1..H+24 et Journalier J+1..J+7).
2. Graphique comparatif 3 centres.
3. Heatmaps des profils diurnes (24h x 12 mois).

Usage :
    python generer_graphiques_modeles.py [--bassin MARNE|SEINE|OISE|TOUS] [--output-dir ./figures]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

DOSSIER_REPO = Path(__file__).resolve().parent
if str(DOSSIER_REPO) not in sys.path:
    sys.path.insert(0, str(DOSSIER_REPO))

from evaluer_modeles_cv import (
    CENTRES,
    FIG_DIR,
    load_water,
    load_weather,
    evaluer_cv_horaire,
    evaluer_cv_journalier,
    tracer_graphique_centre,
    tracer_heatmaps_diurnes,
    main as main_eval,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue les modèles TMPE et génère les graphiques.")
    parser.add_argument(
        "--bassin",
        type=str,
        default="TOUS",
        choices=["MARNE", "OISE", "SEINE", "TOUS"],
        help="Nom du bassin à évaluer ou TOUS (par défaut)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Dossier de sortie pour les graphiques (par défaut ./figures)",
    )
    args = parser.parse_args()

    if args.bassin.upper() == "TOUS":
        main_eval()
    else:
        bassin_key = args.bassin.lower()
        c = CENTRES[bassin_key]
        print(f"\n=======================================================")
        print(f" Évaluation TMPE - {c['name'].upper()}")
        print(f"=======================================================\n")
        water_h = load_water(c["file_hourly"])
        weather = load_weather(c["file_bulletins"])

        couleurs = {"marne": "#1f77b4", "seine": "#2ca02c", "oise": "#ff7f0e"}
        h_data = evaluer_cv_horaire(water_h)
        d_data = evaluer_cv_journalier(water_h, weather)

        tracer_graphique_centre(
            bassin=bassin_key,
            name=c["name"],
            h_data=h_data[:4],
            d_data=d_data,
            col=couleurs[bassin_key],
        )


if __name__ == "__main__":
    main()
