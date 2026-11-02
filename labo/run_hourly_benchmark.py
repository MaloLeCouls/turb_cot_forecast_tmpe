#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark horaire simplifié :
Exécute directement le pipeline officiel turb_cot_forecast sur les 3 centres
(BuildModelsWaterTempHourly & PredictionWaterTempHourly) et mesure les erreurs.
"""

import sys
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Import du package turb_cot_forecast
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast.services.hourly.prediction_hourly import PredictionWaterTempHourly
from turb_cot_forecast.utils.utils import hourly_forecast

CENTRES = [
    {"nom": "Marne (Neuilly)", "fichier": "marne/NEUILP124-PE-TMPE-I-H-O.json"},
    {"nom": "Seine (Choisy)", "fichier": "seine/CHOISP122-PE-TMPE-I-H-O.json"},
    {"nom": "Oise (Ségur)", "fichier": "oise/SEGURAEB-SA-TMPE-I-H-O.json"},
]


def evaluer_centre(nom: str, fichier: str, data_dir: Path):
    print(f"\n{'=' * 60}\n{nom}\n{'=' * 60}")

    # 1. Chargement des données WaterTemp
    with open(data_dir / fichier, "r", encoding="utf-8") as f:
        raw = json.load(f)
    objects = [
        WaterTemp(measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]), value=d["value"])
        for d in raw
        if d["value"] is not None
    ]
    print(f"Chargé : {len(objects):,} mesures")

    # 2. Entraînement via le pipeline officiel
    builder = BuildModelsWaterTempHourly(water_temp_historic=objects)
    model_dict = builder.build_pipeline()

    # 3. Prédiction à H+1..H+24 via le pipeline officiel
    predictor = PredictionWaterTempHourly(params_and_models=model_dict, water_temp_historic=objects)
    preds = predictor.prediction_pipeline()

    # 4. Mesure des erreurs MAE sur l'historique
    series = builder._series
    profile = np.array(model_dict["models"]["diurnal_profile"])
    origins = series.index

    maes = []
    for h in range(1, 25):
        p = hourly_forecast(series, profile, origins, h)
        o = series.reindex(origins + pd.Timedelta(hours=h)).to_numpy(dtype=float)
        valid = np.isfinite(p) & np.isfinite(o)
        maes.append(float(np.mean(np.abs(o[valid] - p[valid]))))

    print(f"MAE H+1..H+24 : {np.mean(maes):.4f} °C")
    print(f"Détail : H+1 = {maes[0]:.4f} °C | H+6 = {maes[5]:.4f} °C | H+12 = {maes[11]:.4f} °C | H+24 = {maes[23]:.4f} °C")
    print(f"Inférence opérationnelle : H+1 -> {preds[0].pred:.2f} °C [{preds[0].lower_bound_95:.2f}, {preds[0].upper_bound_95:.2f}]")
    print(f"                           H+24 -> {preds[-1].pred:.2f} °C [{preds[-1].lower_bound_95:.2f}, {preds[-1].upper_bound_95:.2f}]")


if __name__ == "__main__":
    data_dir = PROJECT_ROOT / "data_json"
    for c in CENTRES:
        evaluer_centre(c["nom"], c["fichier"], data_dir)
