"""
evaluer_modeles_cv.py
---------------------
Calcule et trace les performances réelles (MAE + Intervalle de confiance 95%) 
évaluées par Cross-Validation temporelle (TimeSeriesSplit sur le TEST uniquement).

Usage :
    python evaluer_modeles_cv.py [--bassin marne]
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit

from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.schemas.data_weather import Weather
from turb_cot_forecast.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast.services.daily.build_models_daily import BuildModelsWaterTempDaily
from turb_cot_forecast.utils.utils import (
    water_temp_to_series,
    clean_water_temp,
    HOURLY_CLEANING,
    DAILY_CLEANING,
    bulletins_to_series,
    daily_features,
    hourly_forecast,
)

DATA_DIR = Path("data_json")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CENTRES = {
    "marne": {
        "name": "Marne (Neuilly-sur-Marne)",
        "file_hourly": DATA_DIR / "marne" / "NEUILP124-PE-TMPE-I-H-O.json",
        "file_daily": DATA_DIR / "marne" / "NEUILPEB-PP010-TMPE-I-J-MOY-V.json",
        "file_bulletins": DATA_DIR / "marne" / "meteo_bulletins_marne.json",
    },
    "seine": {
        "name": "Seine (Choisy-le-Roi)",
        "file_hourly": DATA_DIR / "seine" / "CHOISP122-PE-TMPE-I-H-O.json",
        "file_daily": DATA_DIR / "seine" / "CHOISPEB-PP010-TMPE-I-J-MOY-V.json",
        "file_bulletins": DATA_DIR / "seine" / "meteo_bulletins_seine.json",
    },
    "oise": {
        "name": "Oise (Bassin de Ségur)",
        "file_hourly": DATA_DIR / "oise" / "SEGURAEB-SA-TMPE-I-H-O.json",
        "file_daily": DATA_DIR / "oise" / "SEGURAEB-SA-TMPE-I-J-MOY-V.json",
        "file_bulletins": DATA_DIR / "oise" / "meteo_bulletins_oise.json",
    },
}


def load_water(filepath: Path) -> list[WaterTemp]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        WaterTemp(
            measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]),
            value=float(d["value"]) if d["value"] is not None else float("nan"),
        )
        for d in data
    ]


def load_weather(filepath: Path) -> list[Weather]:
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [
        Weather(
            production_timestamp=datetime.fromisoformat(d["production_timestamp"]),
            measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]),
            surface_temperature_celsius_mean=float(d["surface_temperature_celsius_mean"]),
            surface_temperature_celsius_max=float(d["surface_temperature_celsius_max"]),
            precipitation_sum=float(d.get("precipitation_sum", 0.0)),
        )
        for d in data
    ]


def evaluer_cv_horaire(water_objs: list[WaterTemp], n_splits: int = 4):
    print("\n--- 1. ÉVALUATION HORAIRE (TimeSeries CV) ---")
    builder = BuildModelsWaterTempHourly(water_objs, horizon=24)
    series = builder.extract_data()
    metrics, _ = builder.evaluate_cv(series, n_splits=n_splits, max_years=5)
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"]


def evaluer_cv_journalier(water_objs: list[WaterTemp], weather_objs: list[Weather], n_splits: int = 4):
    print("\n--- 2. ÉVALUATION JOURNALIÈRE (TimeSeries CV) ---")
    builder = BuildModelsWaterTempDaily(water_objs, weather_objs, horizon=7)
    builder.extract_data()
    metrics, _ = builder.evaluate_cv(builder._clean_series, builder._bulletins, n_splits=n_splits, max_years=5)
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"]


def main():
    print("=" * 70)
    print("ÉVALUATION DE PERFORMANCE PAR VALIDATION CROISÉE : 3 CENTRES")
    print("Mesuré sur le TEST (5 années glissantes, TimeSeriesSplit)")
    print("=" * 70)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    couleurs = {"marne": "#1f77b4", "seine": "#2ca02c", "oise": "#ff7f0e"}

    for bassin, c in CENTRES.items():
        print(f"\n>> CENTRE : {c['name'].upper()}")
        water_h = load_water(c["file_hourly"])
        water_d = load_water(c["file_daily"])
        weather = load_weather(c["file_bulletins"])

        col = couleurs[bassin]

        # Calcul CV Horaire
        h_horizons, h_maes, h_low, h_high = evaluer_cv_horaire(water_h)
        ax1.plot(h_horizons, h_maes, color=col, lw=2.5, marker="o", ms=4, label=f"{c['name']}")
        ax1.fill_between(
            h_horizons,
            [m + l for m, l in zip(h_maes, h_low)],
            [m + h for m, h in zip(h_maes, h_high)],
            color=col,
            alpha=0.15,
        )

        # Calcul CV Journalier (avec input horaire nettoyé et features J-1, J-2)
        d_horizons, d_maes, d_low, d_high = evaluer_cv_journalier(water_h, weather)
        ax2.plot(d_horizons, d_maes, color=col, lw=2.5, marker="o", ms=6, label=f"{c['name']}")
        ax2.fill_between(
            d_horizons,
            [m + l for m, l in zip(d_maes, d_low)],
            [m + h for m, h in zip(d_maes, d_high)],
            color=col,
            alpha=0.15,
        )

    # 1. Config Horaire
    ax1.set_title("Modèles Horaires TMPE (3 Centres) - CV Test", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax1.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax1.set_xticks([1, 6, 12, 18, 24])
    ax1.grid(False)
    ax1.legend(loc="upper left", frameon=True)

    # 2. Config Journalier
    ax2.set_title("Modèles Journaliers TMPE (3 Centres) - CV Test", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax2.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"J+{j}" for j in range(1, 8)])
    ax2.grid(False)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out_file = FIG_DIR / "performances_cv_3_centres.png"
    fig.savefig(out_file)
    plt.close(fig)

    print("\n" + "=" * 70)
    print(f"-> Graphique global enregistré : {out_file.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()

