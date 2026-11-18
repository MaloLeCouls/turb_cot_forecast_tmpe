"""Fit and save all water temperature models (hourly & daily) in JSON format for the 3 production centers.
Includes StandardScaler for the daily linear regression pipeline.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast_tmpe.services.daily.build_models_daily import BuildModelsWaterTempDaily

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path("data_json")

CENTERS = {
    "marne": {
        "name": "Marne (Neuilly-sur-Marne)",
        "tag_hourly": "NEUILP124-PE-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_marne.json",
    },
    "seine": {
        "name": "Seine (Choisy-le-Roi)",
        "tag_hourly": "CHOISP122-PE-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_seine.json",
    },
    "oise": {
        "name": "Oise (Bassin de Ségur)",
        "tag_hourly": "SEGURAEB-SA-TMPE-I-H-O",
        "bulletins_file": "meteo_bulletins_oise.json",
    },
}

def load_water_data(center_id: str, tag: str) -> list[WaterTemp]:
    filepath = DATA_DIR / center_id / f"{tag}.json"
    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)
    return [
        WaterTemp(
            measure_timestamp=datetime.fromisoformat(r["measure_timestamp"]),
            value=float(r["value"]) if r["value"] is not None else float("nan"),
        )
        for r in records
    ]

def load_weather_bulletins(center_id: str, filename: str) -> list[Weather]:
    filepath = DATA_DIR / center_id / filename
    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)
    return [
        Weather(
            measure_timestamp=datetime.fromisoformat(r["measure_timestamp"]),
            surface_temperature_celsius_mean=float(r["surface_temperature_celsius_mean"]),
            surface_temperature_celsius_max=float(r["surface_temperature_celsius_max"]),
            precipitation_sum=float(r.get("precipitation_sum", 0.0)),
        )
        for r in records
    ]

def main():
    print("=" * 80)
    print("ENTRAÎNEMENT ET PERSISTANCE DES MODÈLES JSON POUR LES 3 CENTRES")
    print("UTILISATION DES BULLETINS MÉTÉO GÉNÉRÉS DEPUIS LA MÉTÉO RÉELLE (DNSI)")
    print("=" * 80)

    summary_records = []

    for center_id, center_info in CENTERS.items():
        name = center_info["name"]
        print("\n" + "-" * 80)
        print(f"CENTRE : {name.upper()}")
        print("-" * 80)

        horodate = datetime.now().strftime("%Y%m%d_%H%M%S")

        # -------------------------------------------------------------
        # A. PIPELINE HORAIRE
        # -------------------------------------------------------------
        tag_h = center_info["tag_hourly"]
        print(f"Chargement horaire : {tag_h}...")
        water_h = load_water_data(center_id, tag_h)
        print(f"  -> {len(water_h):,} points chargés.")

        builder_h = BuildModelsWaterTempHourly(water_temp_historic=water_h, horizon=24)
        model_file_h = MODELS_DIR / f"{horodate}_water_temp_hourly_{center_id}.json"
        res_h = builder_h.build_pipeline(output_path=model_file_h)
        # Copie de référence sans horodate pour compatibilité
        builder_h.save_to_json(MODELS_DIR / f"water_temp_hourly_{center_id}.json", res_h)
        print(f"  -> Modèle horaire sauvegardé : {model_file_h.name} ({model_file_h.stat().st_size:,} octets)")

        # -------------------------------------------------------------
        # B. PIPELINE JOURNALIER (avec StandardScaler & Bulletins Météo)
        # Utilise l'input horaire nettoyé pour calculer les moyennes journalières
        # et les features J-1 et J-2
        # -------------------------------------------------------------
        bulletins_file = center_info["bulletins_file"]
        print(f"Chargement bulletins météo : {bulletins_file}...")
        weather_d = load_weather_bulletins(center_id, bulletins_file)
        print(f"  -> {len(weather_d):,} prévisions météo chargées.")

        builder_d = BuildModelsWaterTempDaily(
            water_temp_historic=water_h,
            weather_forecast_historic=weather_d,
            horizon=7,
        )
        model_file_d = MODELS_DIR / f"{horodate}_water_temp_daily_{center_id}.json"
        res_d = builder_d.build_pipeline(output_path=model_file_d)
        # Copie de référence sans horodate pour compatibilité
        builder_d.save_to_json(MODELS_DIR / f"water_temp_daily_{center_id}.json", res_d)
        print(f"  -> Modèle journalier sauvegardé : {model_file_d.name} ({model_file_d.stat().st_size:,} octets)")

        # Collect coefficients for interpretability table
        for h_idx, m in enumerate(res_d["models"], start=1):
            coefs = m["coef"]
            means = m["scaler_mean"]
            scales = m["scaler_scale"]
            intercept = m["intercept"]
            bounds = res_d["quantile_models"][h_idx - 1]

            # Raw (unscaled) coefficients
            # y = intercept + sum(coef_j * (x_j - mean_j) / scale_j)
            # coef_raw_j = coef_j / scale_j
            # intercept_raw = intercept - sum(coef_j * mean_j / scale_j)
            coefs_raw = [c / s for c, s in zip(coefs, scales)]
            intercept_raw = intercept - sum(c * mean / s for c, mean, s in zip(coefs, means, scales))

            summary_records.append({
                "centre": center_id.capitalize(),
                "horizon": f"J+{h_idx}",
                "air_prevu_beta": coefs[0],
                "air_prevu_raw": coefs_raw[0],
                "eau_t0_m1_beta": coefs[1],
                "eau_t0_m1_raw": coefs_raw[1],
                "eau_t0_m2_beta": coefs[2],
                "eau_t0_m2_raw": coefs_raw[2],
                "sin_beta": coefs[3],
                "cos_beta": coefs[4],
                "intercept_std": intercept,
                "intercept_raw": intercept_raw,
                "bound_lower_95": bounds[0],
                "bound_upper_95": bounds[1],
            })

    # Summary table
    df_summary = pd.DataFrame(summary_records)
    print("\n" + "=" * 80)
    print("COEFFICIENTS NORMALISÉS (BETA STANDARDISÉS) - COMPARAISON DIRECTE")
    print("=" * 80)
    print(df_summary[["centre", "horizon", "air_prevu_beta", "eau_t0_m1_beta", "eau_t0_m2_beta", "sin_beta", "cos_beta"]].to_string(index=False))

    print("\n" + "=" * 80)
    print("COEFFICIENTS BRUTS (NON-STANDARDISÉS) - FORMULE PHYSIQUE (°C)")
    print("=" * 80)
    print(df_summary[["centre", "horizon", "intercept_raw", "air_prevu_raw", "eau_t0_m1_raw", "eau_t0_m2_raw"]].to_string(index=False))

    print("\n" + "=" * 80)
    print("STATISTIQUES DU SCALER (MOYENNE & ÉCART-TYPE D'APPRENTISSAGE) - HORIZON J+1")
    print("=" * 80)
    for center_id in CENTERS:
        model_file = MODELS_DIR / f"water_temp_daily_{center_id}.json"
        with open(model_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        m1 = data["models"][0]
        feats = data["params"]["features"]
        print(f"\nCentre {center_id.capitalize()} :")
        for f_name, mu, sigma in zip(feats, m1["scaler_mean"], m1["scaler_scale"]):
            print(f"  - {f_name:<16}: moyenne = {mu:7.3f} | écart-type = {sigma:6.3f}")

if __name__ == "__main__":
    main()
