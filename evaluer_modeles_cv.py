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
    fit_diurnal_profile,
)

DATA_DIR = Path("data_json")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CENTRES = {
    "marne": {
        "name": "Marne (Neuilly-sur-Marne)",
        "file_hourly": DATA_DIR / "marne" / "NEUILP124-PE-TMPE-I-H-O.json",
        "file_bulletins": DATA_DIR / "marne" / "meteo_bulletins_marne.json",
    },
    "seine": {
        "name": "Seine (Choisy-le-Roi)",
        "file_hourly": DATA_DIR / "seine" / "CHOISP122-PE-TMPE-I-H-O.json",
        "file_bulletins": DATA_DIR / "seine" / "meteo_bulletins_seine.json",
    },
    "oise": {
        "name": "Oise (Bassin de Ségur)",
        "file_hourly": DATA_DIR / "oise" / "SEGURAEB-SA-TMPE-I-H-O.json",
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
    profile = fit_diurnal_profile(series)
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"], profile


def evaluer_cv_journalier(water_objs: list[WaterTemp], weather_objs: list[Weather], n_splits: int = 4):
    print("\n--- 2. ÉVALUATION JOURNALIÈRE (TimeSeries CV) ---")
    builder = BuildModelsWaterTempDaily(water_objs, weather_objs, horizon=7)
    builder.extract_data()
    metrics, _ = builder.evaluate_cv(builder._clean_series, builder._bulletins, n_splits=n_splits, max_years=5)
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"]


def tracer_graphique_centre(bassin: str, name: str, h_data, d_data, col: str):
    """Génère le graphique de performance dédié pour un centre (2 sous-graphiques)."""
    h_horizons, h_maes, h_low, h_high = h_data
    d_horizons, d_maes, d_low, d_high = d_data

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # 1. Horaire
    ax1.plot(h_horizons, h_maes, color=col, lw=2.5, marker="o", ms=4, label=f"MAE (Moyenne = {np.mean(h_maes):.3f} °C)")
    ax1.fill_between(
        h_horizons,
        [m + l for m, l in zip(h_maes, h_low)],
        [m + h for m, h in zip(h_maes, h_high)],
        color=col,
        alpha=0.2,
        label="Intervalle de confiance 95 %",
    )
    ax1.set_title(f"Modèle Horaire TMPE - {name}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax1.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax1.set_xticks([1, 6, 12, 18, 24])
    ax1.set_ylim(0, max(h_maes) * 1.5)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")

    # 2. Journalier
    ax2.plot(d_horizons, d_maes, color=col, lw=2.5, marker="s", ms=5, label=f"MAE (Moyenne = {np.mean(d_maes):.3f} °C)")
    ax2.fill_between(
        d_horizons,
        [m + l for m, l in zip(d_maes, d_low)],
        [m + h for m, h in zip(d_maes, d_high)],
        color=col,
        alpha=0.2,
        label="Intervalle de confiance 95 %",
    )
    ax2.set_title(f"Modèle Journalier TMPE (J-1/J-2) - {name}", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax2.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"J+{j}" for j in range(1, 8)])
    ax2.set_ylim(0, max(d_maes) * 1.4)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")

    fig.suptitle(f"Performance Prédictive TMPE (Évaluation CV Test 5 ans) - {name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_file = FIG_DIR / f"performances_cv_{bassin}.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Graphique individuel enregistré : {out_file.name}")


def tracer_heatmaps_diurnes(profils: dict):
    """Génère un panneau de 3 heatmaps pour les profils diurnes (Marne, Seine, Oise)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=150, sharey=True)
    mois_labels = ["Jan", "Fév", "Mar", "Avr", "Mai", "Jui", "Juil", "Aoû", "Sep", "Oct", "Nov", "Déc"]

    # Borne symétrique pour la colormap
    max_val = max(np.max(np.abs(profil)) for name, profil in profils.values())
    vmax = round(float(max_val) + 0.1, 1)

    im = None
    for ax, (bassin, (name, profil)) in zip(axes, profils.items()):
        im = ax.imshow(
            profil,
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            aspect="auto",
            origin="lower",
            extent=[0.5, 12.5, -0.5, 23.5],
        )
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Mois", fontsize=11)
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(mois_labels, fontsize=9)
        ax.set_yticks(range(0, 24, 2))
        ax.set_yticklabels([f"{h:02d}h" for h in range(0, 24, 2)], fontsize=9)
        ax.grid(False)

    axes[0].set_ylabel("Heure de la journée (UTC)", fontsize=11)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), orientation="vertical", shrink=0.8, pad=0.02)
    cbar.set_label("Écart moyen à la moyenne journalière (°C)", fontsize=11)

    fig.suptitle("Profils Thermiques Diurnes Moyen (24h x 12 mois) - Marne, Seine, Oise", fontsize=14, fontweight="bold", y=1.02)
    out_file = FIG_DIR / "heatmaps_profils_diurnes.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Heatmaps diurnes enregistrées : {out_file.name}")


def main():
    print("=" * 70)
    print("ÉVALUATION DE PERFORMANCE PAR VALIDATION CROISÉE : 3 CENTRES")
    print("Mesuré sur le TEST (5 années glissantes, TimeSeriesSplit)")
    print("=" * 70)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    couleurs = {"marne": "#1f77b4", "seine": "#2ca02c", "oise": "#ff7f0e"}
    profils = {}

    for bassin, c in CENTRES.items():
        print(f"\n>> CENTRE : {c['name'].upper()}")
        water_h = load_water(c["file_hourly"])
        weather = load_weather(c["file_bulletins"])

        col = couleurs[bassin]

        # Calcul CV Horaire
        h_horizons, h_maes, h_low, h_high, profile = evaluer_cv_horaire(water_h)
        profils[bassin] = (c["name"], profile)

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

        # Tracer le graphique individuel du centre
        tracer_graphique_centre(
            bassin=bassin,
            name=c["name"],
            h_data=(h_horizons, h_maes, h_low, h_high),
            d_data=(d_horizons, d_maes, d_low, d_high),
            col=col,
        )

    # 1. Config Horaire Global
    ax1.set_title("Modèles Horaires TMPE (3 Centres) - CV Test", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax1.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax1.set_xticks([1, 6, 12, 18, 24])
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", frameon=True)

    # 2. Config Journalier Global
    ax2.set_title("Modèles Journaliers TMPE (3 Centres, J-1/J-2) - CV Test", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax2.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"J+{j}" for j in range(1, 8)])
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out_file = FIG_DIR / "performances_cv_3_centres.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    # 3. Heatmaps des profils diurnes
    tracer_heatmaps_diurnes(profils)

    print("\n" + "=" * 70)
    print(f"-> Graphique global enregistré : {out_file.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()

