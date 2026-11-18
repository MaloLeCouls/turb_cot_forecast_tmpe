"""
predire_temperature_eau.py
--------------------------
Script opérationnel d'inférence directe à partir des modèles JSON sauvegardés.
Génère les 24 prévisions horaires (H+1..H+24) et les 7 prévisions journalières (J+1..J+7).

Usage :
    python predire_temperature_eau.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

_REPO_PARENT = str(Path(__file__).resolve().parents[2])
if _REPO_PARENT not in sys.path:
    sys.path.insert(0, _REPO_PARENT)

from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.services.hourly.prediction_hourly import PredictionWaterTempHourly
from turb_cot_forecast_tmpe.services.daily.prediction_daily import PredictionWaterTempDaily
from turb_cot_forecast_tmpe.utils.utils import find_latest_model_path, preds_to_json

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_DIR = Path("data_json")
MODELS_DIR = Path("models")

CENTRES = [
    {
        "id": "marne",
        "name": "Marne (Neuilly-sur-Marne)",
        "tag_hourly": "NEUILP124-PE-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_marne.json",
    },
    {
        "id": "seine",
        "name": "Seine (Choisy-le-Roi)",
        "tag_hourly": "CHOISP122-PE-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_seine.json",
    },
    {
        "id": "oise",
        "name": "Oise (Bassin de Ségur)",
        "tag_hourly": "SEGURAEB-SA-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_oise.json",
    },
]


def load_water_data(center_id: str, tag: str) -> list[WaterTemp]:
    """Charge les données d'eau."""
    filepath = DATA_DIR / center_id / f"{tag}.json"
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        WaterTemp(
            measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]),
            value=float(d["value"]) if d["value"] is not None else float("nan"),
        )
        for d in data
    ]


def load_bulletins(center_id: str, filename: str) -> list[Weather]:
    """Charge les bulletins météo."""
    filepath = DATA_DIR / center_id / filename
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        Weather(
            measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]),
            surface_temperature_celsius_mean=float(d["surface_temperature_celsius_mean"]),
            surface_temperature_celsius_max=float(d["surface_temperature_celsius_max"]),
            precipitation_sum=float(d.get("precipitation_sum", 0.0)),
        )
        for d in data
    ]


def main():
    print("=" * 80)
    print("PRÉVISIONS TMPE EN DIRECT (À PARTIR DES MODÈLES JSON DÉJÀ CRÉÉS)")
    print("=" * 80)

    for c in CENTRES:
        print("\n" + "-" * 80)
        print(f">> CENTRE : {c['name'].upper()}")
        print("-" * 80)

        # -------------------------------------------------------------
        # 1. INFÉRENCE HORAIRE (H+1 à H+24)
        # -------------------------------------------------------------
        try:
            model_file_h = find_latest_model_path(MODELS_DIR, c["id"], model_type="hourly")
        except FileNotFoundError:
            print(f"  [Erreur] Modèle horaire introuvable pour {c['id']}. Lancez d'abord l'entraînement.")
            continue

        with open(model_file_h, "r", encoding="utf-8") as f:
            model_dict_h = json.load(f)

        water_all = load_water_data(c["id"], c["tag_hourly"])
        # On utilise les 48 dernières heures disponibles
        water_recent_h = water_all[-72:]

        predictor_h = PredictionWaterTempHourly(
            params_and_models=model_dict_h,
            water_temp_historic=water_recent_h,
        )
        preds_h = predictor_h.prediction_pipeline()

        t0_h = preds_h[0].predicted_date - timedelta(hours=1)
        statut_h = "[Mode: NOMINAL]" if not preds_h[0].is_degraded else f"[Mode: DÉGRADÉ - {preds_h[0].degraded_reason}]"
        print(f"\n[HORAIRE H+1 à H+24] Modèle: {model_file_h.name} {statut_h}")
        print(f"  Prévisions depuis T0 = {t0_h.strftime('%Y-%m-%d %H:%M')} :")
        print(f"  - H+1  ({preds_h[0].predicted_date.strftime('%Y-%m-%d %H:%M')})  : {preds_h[0].pred:5.2f} °C  [{preds_h[0].lower_bound_95:5.2f} ; {preds_h[0].upper_bound_95:5.2f}]")
        print(f"  - H+6  ({preds_h[5].predicted_date.strftime('%Y-%m-%d %H:%M')})  : {preds_h[5].pred:5.2f} °C  [{preds_h[5].lower_bound_95:5.2f} ; {preds_h[5].upper_bound_95:5.2f}]")
        print(f"  - H+12 ({preds_h[11].predicted_date.strftime('%Y-%m-%d %H:%M')}) : {preds_h[11].pred:5.2f} °C  [{preds_h[11].lower_bound_95:5.2f} ; {preds_h[11].upper_bound_95:5.2f}]")
        print(f"  - H+24 ({preds_h[23].predicted_date.strftime('%Y-%m-%d %H:%M')}) : {preds_h[23].pred:5.2f} °C  [{preds_h[23].lower_bound_95:5.2f} ; {preds_h[23].upper_bound_95:5.2f}]")

        # -------------------------------------------------------------
        # 2. INFÉRENCE JOURNALIÈRE (J+1 à J+7)
        # -------------------------------------------------------------
        try:
            model_file_d = find_latest_model_path(MODELS_DIR, c["id"], model_type="daily")
        except FileNotFoundError:
            print(f"  [Erreur] Modèle journalier introuvable pour {c['id']}. Lancez d'abord l'entraînement.")
            continue

        with open(model_file_d, "r", encoding="utf-8") as f:
            model_dict_d = json.load(f)

        # Date d'inférence journalière de test (fin octobre 2026)
        t0_d = datetime(2026, 10, 25)
        water_infer_d = [w for w in water_all if w.measure_timestamp < t0_d]
        bulletins_all = load_bulletins(c["id"], c["bulletins_file"])
        bulletins_infer_d = [
            b for b in bulletins_all
            if t0_d < b.measure_timestamp <= t0_d + timedelta(days=7)
        ]

        predictor_d = PredictionWaterTempDaily(
            params_and_models=model_dict_d,
            water_temp_historic=water_infer_d,
            weather_forecast=bulletins_infer_d,
            prediction_date=t0_d,
        )
        preds_d = predictor_d.prediction_pipeline()

        statut_d = "[Mode: NOMINAL]" if not preds_d[0].is_degraded else f"[Mode: DÉGRADÉ - {preds_d[0].degraded_reason}]"
        print(f"\n[JOURNALIER J+1 à J+7] Modèle: {model_file_d.name} {statut_d}")
        print(f"  Prévisions depuis T0 = {t0_d.strftime('%Y-%m-%d')} :")
        for p in preds_d:
            d_str = p.predicted_date.strftime("%Y-%m-%d")
            h = p.time_horizon_in_days + 1
            print(f"  - J+{h} ({d_str}) : {p.pred:5.2f} °C  [{p.lower_bound_95:5.2f} ; {p.upper_bound_95:5.2f}]")

        # Exemple d'export JSON de la 1ère prévision
        print(f"\n  [Exemple JSON sérialisé H+1] :")
        print(f"  {json.loads(preds_to_json([preds_h[0]]))}")

    print("\n" + "=" * 80)
    print("INFÉRENCES TERMINÉES SUR LES 3 CENTRES")
    print("=" * 80)


if __name__ == "__main__":
    main()
