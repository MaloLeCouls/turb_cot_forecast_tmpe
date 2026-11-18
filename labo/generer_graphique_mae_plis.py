"""
generer_graphique_mae_plis.py
-----------------------------
Génère le graphique d'analyse de la stabilité temporelle :
MAE de chaque pli (Fold 1..4) de la validation croisée temporelle (TimeSeriesSplit sur 5 ans)
pour les modèles Horaires (H+1..H+24) et Journaliers (J+1..J+7) sur les 3 centres.

Sortie :
    figures/mae_par_pli_3_centres.png
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast_tmpe.services.daily.build_models_daily import BuildModelsWaterTempDaily
from turb_cot_forecast_tmpe.utils.utils import fit_diurnal_profile, hourly_forecast, daily_features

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
            measure_timestamp=datetime.fromisoformat(d["measure_timestamp"]),
            surface_temperature_celsius_mean=float(d["surface_temperature_celsius_mean"]),
            surface_temperature_celsius_max=float(d["surface_temperature_celsius_max"]),
            precipitation_sum=float(d.get("precipitation_sum", 0.0)),
        )
        for d in data
    ]


def calculer_mae_plis_horaire(water_objs: list[WaterTemp], n_splits: int = 4):
    builder = BuildModelsWaterTempHourly(water_objs, horizon=24)
    clean = builder.extract_data().dropna()
    start_5y = clean.last_valid_index() - pd.DateOffset(years=5)
    clean = clean[clean.index >= start_5y]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds_data = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(clean), 1):
        s_train, s_test = clean.iloc[train_idx], clean.iloc[test_idx]
        profile = fit_diurnal_profile(s_train)
        maes = []
        for h in range(1, 25):
            origins = s_test.index[:-h]
            targets = s_test.reindex(origins + pd.Timedelta(hours=h))
            preds = hourly_forecast(s_test, profile, origins, h)
            err = np.abs(targets.to_numpy() - preds)
            maes.append(float(np.nanmean(err)))

        period_str = f"Pli {fold_idx} ({s_test.index[0].strftime('%m/%y')} - {s_test.index[-1].strftime('%m/%y')})"
        folds_data.append({
            "fold": fold_idx,
            "label": period_str,
            "maes": maes,
            "mean_mae": float(np.mean(maes)),
        })
    return folds_data


def calculer_mae_plis_journalier(water_objs: list[WaterTemp], weather_objs: list[Weather], n_splits: int = 4):
    builder = BuildModelsWaterTempDaily(water_objs, weather_objs, horizon=7)
    builder.extract_data()
    clean = builder._clean_series.dropna()
    bulletins = builder._bulletins
    start_5y = clean.last_valid_index() - pd.DateOffset(years=5)
    clean = clean[clean.index >= start_5y]

    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds_data = []

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(clean), 1):
        s_train, s_test = clean.iloc[train_idx], clean.iloc[test_idx]
        maes = []
        for h in range(1, 8):
            df_tr = daily_features(s_train, bulletins, horizon=h)
            df_tr["y"] = s_train.shift(-h)
            df_tr = df_tr.dropna()

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("reg", LinearRegression()),
            ])
            pipe.fit(df_tr[BuildModelsWaterTempDaily.FEATURES], df_tr["y"])

            df_te = daily_features(s_test, bulletins, horizon=h)
            df_te["y"] = s_test.shift(-h)
            df_te = df_te.dropna()
            preds = pipe.predict(df_te[BuildModelsWaterTempDaily.FEATURES])
            err = np.abs(df_te["y"].to_numpy() - preds)
            maes.append(float(np.nanmean(err)))

        period_str = f"Pli {fold_idx} ({s_test.index[0].strftime('%m/%y')} - {s_test.index[-1].strftime('%m/%y')})"
        folds_data.append({
            "fold": fold_idx,
            "label": period_str,
            "maes": maes,
            "mean_mae": float(np.mean(maes)),
        })
    return folds_data


def main():
    print("=" * 80)
    print("CALCUL ET GÉNÉRATION DU GRAPHIQUE DES MAE PAR PLI (STABILITÉ TEMPORELLE)")
    print("=" * 80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=150)
    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a"]
    markers = ["o", "s", "^", "D"]

    horizons_h = list(range(1, 25))
    horizons_d = list(range(1, 8))

    for col_idx, (bassin_id, b_info) in enumerate(CENTRES.items()):
        print(f"\nCalcul pour {b_info['name']}...")
        water_data = load_water(b_info["file_hourly"])
        weather_data = load_weather(b_info["file_bulletins"])

        folds_h = calculer_mae_plis_horaire(water_data)
        folds_d = calculer_mae_plis_journalier(water_data, weather_data)

        # 1. Row 0: Horaire
        ax_h = axes[0, col_idx]
        all_h_maes = []
        for f_idx, f in enumerate(folds_h):
            ax_h.plot(
                horizons_h,
                f["maes"],
                color=colors[f_idx],
                marker=markers[f_idx],
                ms=4,
                lw=1.8,
                label=f"{f['label']} (moy={f['mean_mae']:.2f}°C)",
            )
            all_h_maes.append(f["maes"])

        mean_curve_h = np.mean(all_h_maes, axis=0)
        ax_h.plot(horizons_h, mean_curve_h, color="black", linestyle="--", lw=2.2, label=f"Moyenne globale ({np.mean(mean_curve_h):.2f}°C)")

        ax_h.set_title(f"Horaire - {b_info['name']}", fontsize=11, fontweight="bold")
        ax_h.set_xlabel("Horizon (heures)", fontsize=10)
        ax_h.set_ylabel("MAE (°C)", fontsize=10)
        ax_h.set_xticks([1, 6, 12, 18, 24])
        ax_h.set_ylim(0.0, 0.40)
        ax_h.grid(True, linestyle="--", alpha=0.4)
        ax_h.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

        # 2. Row 1: Journalier
        ax_d = axes[1, col_idx]
        all_d_maes = []
        for f_idx, f in enumerate(folds_d):
            ax_d.plot(
                horizons_d,
                f["maes"],
                color=colors[f_idx],
                marker=markers[f_idx],
                ms=5,
                lw=2.0,
                label=f"{f['label']} (moy={f['mean_mae']:.2f}°C)",
            )
            all_d_maes.append(f["maes"])

        mean_curve_d = np.mean(all_d_maes, axis=0)
        ax_d.plot(horizons_d, mean_curve_d, color="black", linestyle="--", lw=2.4, label=f"Moyenne globale ({np.mean(mean_curve_d):.2f}°C)")

        ax_d.set_title(f"Journalier - {b_info['name']}", fontsize=11, fontweight="bold")
        ax_d.set_xlabel("Horizon (jours)", fontsize=10)
        ax_d.set_ylabel("MAE (°C)", fontsize=10)
        ax_d.set_xticks(horizons_d)
        ax_d.set_xticklabels([f"J+{j}" for j in horizons_d])
        ax_d.set_ylim(0.15, 0.95)
        ax_d.grid(True, linestyle="--", alpha=0.4)
        ax_d.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")

    fig.suptitle(
        "Stabilité Temporelle des Modèles TMPE : MAE par Pli de Test (TimeSeriesSplit sur 5 ans)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()

    out_file = FIG_DIR / "mae_par_pli_3_centres.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 80)
    print(f"Graphique enregistré avec succès : {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()

