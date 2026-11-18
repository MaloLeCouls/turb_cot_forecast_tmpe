import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast_tmpe.services.hourly.prediction_hourly import PredictionWaterTempHourly
from turb_cot_forecast_tmpe.services.daily.build_models_daily import BuildModelsWaterTempDaily
from turb_cot_forecast_tmpe.services.daily.prediction_daily import PredictionWaterTempDaily

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_DIR = Path("data_json")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

def load_water_series(center_id: str, tag: str) -> list[WaterTemp]:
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

def load_weather_bulletins(center_id: str, filename: str) -> list[Weather]:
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
    print("PIPELINE COMPLET TMPE : HORAIRE & JOURNALIER (3 CENTRES)")
    print("BULLETINS MÉTÉO-FRANCE GÉNÉRÉS DEPUIS LA MÉTÉO RÉELLE (2020-2026, DNSI)")
    print("=" * 80)

    for c in CENTRES:
        print("\n" + "=" * 80)
        print(f">> CENTRE : {c['name'].upper()}")
        print("=" * 80)

        # pipeline heure
        print("\n--- 1. PIPELINE HORAIRE ---")
        water_hourly = load_water_series(c["id"], c["tag_hourly"])
        print(f"  [Données] {len(water_hourly):,} mesures horaires ({c['tag_hourly']})")

        horodate = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Entraînement & Sauvegarde JSON
        builder_h = BuildModelsWaterTempHourly(water_temp_historic=water_hourly, horizon=24)
        model_path_h = MODELS_DIR / f"{horodate}_water_temp_hourly_{c['id']}.json"
        model_dict_h = builder_h.build_pipeline(output_path=model_path_h)
        builder_h.save_to_json(MODELS_DIR / f"water_temp_hourly_{c['id']}.json", model_dict_h)
        print(f"  [Modèle]  Sauvegardé : {model_path_h.name}")

        # inférence 24h
        predictor_h = PredictionWaterTempHourly(
            params_and_models=model_dict_h,
            water_temp_historic=water_hourly,
        )
        preds_h = predictor_h.prediction_pipeline()
        print(f"  [Prévisions] 24 prévisions horaires générées :")
        print(f"    H+1  : {preds_h[0].predicted_date} -> {preds_h[0].pred:.2f}°C [{preds_h[0].lower_bound_95:.2f}°C, {preds_h[0].upper_bound_95:.2f}°C]")
        print(f"    H+24 : {preds_h[-1].predicted_date} -> {preds_h[-1].pred:.2f}°C [{preds_h[-1].lower_bound_95:.2f}°C, {preds_h[-1].upper_bound_95:.2f}°C]")

        # pipeline jour
        print("\n--- 2. PIPELINE JOURNALIER ---")
        weather_bulletins = load_weather_bulletins(c["id"], c["bulletins_file"])
        print(f"  [Données] {len(water_hourly):,} mesures horaires nettoyées et agrégées ({c['tag_hourly']})")
        print(f"  [Données] {len(weather_bulletins):,} prévisions météo (bulletins {c['bulletins_file']})")

        # train (input horaire, nettoyage horaire, moyennes jour, features J-1 et J-2)
        builder_d = BuildModelsWaterTempDaily(
            water_temp_historic=water_hourly,
            weather_forecast_historic=weather_bulletins,
            horizon=7,
        )
        model_path_d = MODELS_DIR / f"{horodate}_water_temp_daily_{c['id']}.json"
        model_dict_d = builder_d.build_pipeline(output_path=model_path_d)
        builder_d.save_to_json(MODELS_DIR / f"water_temp_daily_{c['id']}.json", model_dict_d)
        print(f"  [Modèle]  Sauvegardé : {model_path_d.name}")

        # predict le jour t0 (toutes les heures jusqu'à t0-1 sont disponibles, t0 est en cours)
        t0 = datetime(2026, 10, 25)
        water_infer = [w for w in water_hourly if w.measure_timestamp < t0]
        bulletins_infer = [b for b in weather_bulletins if t0 < b.measure_timestamp <= t0 + timedelta(days=7)]

        predictor_d = PredictionWaterTempDaily(
            params_and_models=model_dict_d,
            water_temp_historic=water_infer,
            weather_forecast=bulletins_infer,
            prediction_date=t0,
        )
        preds_d = predictor_d.prediction_pipeline()
        print(f"  [Prévisions] Inférence 7j :")
        for p in preds_d:
            d_str = p.predicted_date.strftime("%Y-%m-%d")
            print(f"    J+{p.time_horizon_in_days+1} ({d_str}) : {p.pred:.2f}°C [{p.lower_bound_95:.2f}°C, {p.upper_bound_95:.2f}°C]")

    print("\n" + "=" * 80)
    print("PIPELINE EXÉCUTÉ AVEC SUCCÈS SUR LES 3 CENTRES")
    print("=" * 80)

if __name__ == "__main__":
    main()
