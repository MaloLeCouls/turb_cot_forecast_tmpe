"""
evaluer_modeles_cv.py
---------------------
Calcule et trace les performances réelles par validation croisée temporelle (TimeSeriesSplit sur 5 ans) :
1. mae_3_centres.png : Courbes des MAE des 3 centres (Horaire H+1..H+24 et Journalier J+1..J+7).
2. intervalles_confiance_3_centres.png : Intervalles d'incertitude 95 % centrés sur 0 pour les 3 centres.

Usage :
    python evaluer_modeles_cv.py
"""

import json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.schemas.data_weather import Weather
from turb_cot_forecast.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast.services.daily.build_models_daily import BuildModelsWaterTempDaily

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
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"]


def evaluer_cv_journalier(water_objs: list[WaterTemp], weather_objs: list[Weather], n_splits: int = 4):
    print("\n--- 2. ÉVALUATION JOURNALIÈRE (TimeSeries CV) ---")
    builder = BuildModelsWaterTempDaily(water_objs, weather_objs, horizon=7)
    builder.extract_data()
    metrics, _ = builder.evaluate_cv(builder._clean_series, builder._bulletins, n_splits=n_splits, max_years=5)
    return metrics["horizons"], metrics["mae"], metrics["q_low"], metrics["q_high"]


def tracer_graphique_mae(data_horaire: dict, data_journalier: dict):
    """Génère le graphique comparatif des MAE des 3 centres avec échelles affinées et traits continus."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)

    styles = {
        "marne": {"color": "#1f77b4", "marker": "o", "name": "Marne"},
        "seine": {"color": "#2ca02c", "marker": "s", "name": "Seine"},
        "oise": {"color": "#ff7f0e", "marker": "^", "name": "Oise"},
    }

    # 1. HORAIRE (H+1 à H+24) - Tout en trait continu
    for bassin, (name, horizons, maes) in data_horaire.items():
        st = styles[bassin]
        ax1.plot(
            horizons,
            maes,
            color=st["color"],
            linestyle="-",
            marker=st["marker"],
            lw=2.2,
            ms=5,
            label=f"{name} (Moy. = {np.mean(maes):.3f} °C)",
        )

    ax1.set_title("Modèles Horaires TMPE (H+1 à H+24) - MAE", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax1.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax1.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24])
    ax1.set_ylim(0.0, 0.31)
    ax1.set_yticks(np.arange(0.0, 0.35, 0.05))
    ax1.set_yticks(np.arange(0.0, 0.31, 0.01), minor=True)
    ax1.grid(True, which="major", linestyle="--", alpha=0.5)
    ax1.grid(True, which="minor", linestyle=":", alpha=0.2)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.5)

    # 2. JOURNALIER (J+1 à J+7) - Échelle ultra-resserrée [0.215 - 0.795] °C & Annotations
    for bassin, (name, horizons, maes) in data_journalier.items():
        st = styles[bassin]
        ax2.plot(
            horizons,
            maes,
            color=st["color"],
            linestyle="-",
            marker=st["marker"],
            lw=2.5,
            ms=6,
            label=f"{name} (Moy. = {np.mean(maes):.3f} °C | J+1: {maes[0]:.3f} °C, J+7: {maes[-1]:.3f} °C)",
        )

    # Annotations explicites à J+1 et J+7 pour lever toute ambiguïté visuelle
    y_offsets_j1 = {"marne": +0.007, "oise": 0.0, "seine": -0.009}
    y_offsets_j7 = {"seine": +0.007, "marne": 0.0, "oise": -0.008}

    for bassin, (name, horizons, maes) in data_journalier.items():
        st = styles[bassin]
        # J+1
        val_j1 = maes[0]
        off_1 = y_offsets_j1.get(bassin, 0.0)
        ax2.annotate(
            f"{st['name']}: {val_j1:.3f}°C",
            xy=(1, val_j1),
            xytext=(1.25, val_j1 + off_1),
            fontsize=8.5,
            fontweight="bold",
            color=st["color"],
            arrowprops=dict(arrowstyle="->", color=st["color"], lw=0.8),
        )
        # J+7
        val_j7 = maes[-1]
        off_7 = y_offsets_j7.get(bassin, 0.0)
        ax2.annotate(
            f"{st['name']}: {val_j7:.3f}°C",
            xy=(7, val_j7),
            xytext=(5.6, val_j7 + off_7),
            fontsize=8.5,
            fontweight="bold",
            color=st["color"],
            arrowprops=dict(arrowstyle="->", color=st["color"], lw=0.8),
        )

    ax2.set_title("Modèles Journaliers TMPE (J+1 à J+7) - MAE (Zoom ultra-précis)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax2.set_ylabel("Erreur absolue moyenne - MAE (°C)", fontsize=11)
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"J+{j}" for j in range(1, 8)])
    # Échelle calée au plus près des données [0.215, 0.795]
    ax2.set_ylim(0.215, 0.795)
    ax2.set_yticks(np.arange(0.22, 0.81, 0.04))
    ax2.set_yticks(np.arange(0.22, 0.80, 0.01), minor=True)
    ax2.grid(True, which="major", linestyle="--", alpha=0.5)
    ax2.grid(True, which="minor", linestyle=":", alpha=0.2)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9.2)

    fig.suptitle("Erreurs Absolues Moyennes (MAE) - 3 Centres (Marne, Seine, Oise)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    out_file = FIG_DIR / "mae_3_centres.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Graphique MAE (traits continus & zoom) enregistré : {out_file.name}")


def tracer_graphique_coefficients():
    """Génère le graphique comparatif des montants absolus des coefficients physiques des modèles journaliers."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=150)
    (ax1, ax2), (ax3, ax4) = axes

    styles = {
        "marne": {"color": "#1f77b4", "marker": "o", "label": "Marne (Neuilly)"},
        "seine": {"color": "#2ca02c", "marker": "s", "label": "Seine (Choisy)"},
        "oise": {"color": "#ff7f0e", "marker": "^", "label": "Oise (Ségur)"},
    }

    horizons = list(range(1, 8))

    for bassin, st in styles.items():
        model_file = Path("models") / f"water_temp_daily_{bassin}.json"
        with open(model_file, "r", encoding="utf-8") as f:
            d = json.load(f)

        coefs_air = []
        coefs_m1 = []
        coefs_m2 = []
        net_inertie = []

        for h in horizons:
            m = d["models"][h - 1]
            scales = m["scaler_scale"]
            # Coefficients physiques réels non-standardisés (°C/°C)
            w_air = m["coef"][0] / scales[0]
            w_m1 = m["coef"][1] / scales[1]
            w_m2 = m["coef"][2] / scales[2]

            coefs_air.append(abs(w_air))
            coefs_m1.append(abs(w_m1))
            coefs_m2.append(abs(w_m2))
            net_inertie.append(w_m1 + w_m2)

        # 1. Sensibilité Météo
        ax1.plot(horizons, coefs_air, color=st["color"], linestyle="-", lw=2.4, marker=st["marker"], ms=6, label=st["label"])

        # 2. Eau J-1 (Inertie)
        ax2.plot(horizons, coefs_m1, color=st["color"], linestyle="-", lw=2.4, marker=st["marker"], ms=6, label=st["label"])

        # 3. Eau J-2 (Pente / Amortissement)
        ax3.plot(horizons, coefs_m2, color=st["color"], linestyle="-", lw=2.4, marker=st["marker"], ms=6, label=st["label"])

        # 4. Inertie Nette (J-1 + J-2)
        ax4.plot(horizons, net_inertie, color=st["color"], linestyle="-", lw=2.4, marker=st["marker"], ms=6, label=st["label"])

    # 1. Mise en forme Météo
    ax1.set_title("1. Poids Absolu Météo : |w_air| (°C eau / °C air)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Sensibilité absolue à l'air (°C / °C)", fontsize=10)
    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"J+{j}" for j in horizons])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#ccc")

    # 2. Mise en forme Eau J-1
    ax2.set_title("2. Mémoire d'Hier : |w_eau(J-1)|", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Poids absolu", fontsize=10)
    ax2.set_xticks(horizons)
    ax2.set_xticklabels([f"J+{j}" for j in horizons])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#ccc")

    # 3. Mise en forme Eau J-2
    ax3.set_title("3. Pente d'Avant-hier : |w_eau(J-2)| (Amortisseur)", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Poids absolu", fontsize=10)
    ax3.set_xlabel("Horizon de prévision (jours)", fontsize=10)
    ax3.set_xticks(horizons)
    ax3.set_xticklabels([f"J+{j}" for j in horizons])
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#ccc")

    # 4. Mise en forme Inertie Nette
    ax4.set_title("4. Mémoire Thermique Nette de l'Eau : w(J-1) + w(J-2)", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Poids net conservé de l'eau", fontsize=10)
    ax4.set_xlabel("Horizon de prévision (jours)", fontsize=10)
    ax4.set_xticks(horizons)
    ax4.set_xticklabels([f"J+{j}" for j in horizons])
    ax4.grid(True, linestyle="--", alpha=0.4)
    ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#ccc")

    fig.suptitle("Montant Absolu des Coefficients Physiques des Modèles Journaliers selon le Centre", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_file = FIG_DIR / "coefficients_3_centres.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Graphique Coefficients enregistré : {out_file.name}")


def tracer_graphique_ic_zero(data_horaire: dict, data_journalier: dict):
    """Génère le graphique des intervalles de confiance 95 % centrés sur 0 pour les 3 centres."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    couleurs = {"marne": "#1f77b4", "seine": "#2ca02c", "oise": "#ff7f0e"}

    # Lignes zéro de référence
    ax1.axhline(0, color="black", linestyle="--", lw=1.2, alpha=0.7, label="Référence (0 °C)")
    ax2.axhline(0, color="black", linestyle="--", lw=1.2, alpha=0.7, label="Référence (0 °C)")

    # 1. Horaire
    for bassin, (name, horizons, q_low, q_high) in data_horaire.items():
        col = couleurs[bassin]
        ax1.plot(horizons, q_high, color=col, lw=1.8, linestyle="-", marker="o", ms=3)
        ax1.plot(horizons, q_low, color=col, lw=1.8, linestyle="-", marker="o", ms=3)
        ax1.fill_between(
            horizons,
            q_low,
            q_high,
            color=col,
            alpha=0.15,
            label=f"{name} (95 %)",
        )

    ax1.set_title("Modèles Horaires TMPE (H+1 à H+24) - IC 95 % centrés sur 0", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax1.set_ylabel("Erreur résiduelle centrée sur 0 (°C)", fontsize=11)
    ax1.set_xticks([1, 6, 12, 18, 24])
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")

    # 2. Journalier
    for bassin, (name, horizons, q_low, q_high) in data_journalier.items():
        col = couleurs[bassin]
        ax2.plot(horizons, q_high, color=col, lw=1.8, linestyle="-", marker="s", ms=4)
        ax2.plot(horizons, q_low, color=col, lw=1.8, linestyle="-", marker="s", ms=4)
        ax2.fill_between(
            horizons,
            q_low,
            q_high,
            color=col,
            alpha=0.15,
            label=f"{name} (95 %)",
        )

    ax2.set_title("Modèles Journaliers TMPE (J+1 à J+7) - IC 95 % centrés sur 0", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax2.set_ylabel("Erreur résiduelle centrée sur 0 (°C)", fontsize=11)
    ax2.set_xticks(range(1, 8))
    ax2.set_xticklabels([f"J+{j}" for j in range(1, 8)])
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")

    fig.suptitle("Intervalles de Confiance à 95 % (Résidus centrés sur 0) - 3 Centres", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout()
    out_file = FIG_DIR / "intervalles_confiance_3_centres.png"
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Graphique IC centrés sur 0 enregistré : {out_file.name}")


def main():
    print("=" * 70)
    print("ÉVALUATION DE PERFORMANCE PAR VALIDATION CROISÉE : 3 CENTRES")
    print("Mesuré sur le TEST (5 années glissantes, TimeSeriesSplit)")
    print("=" * 70)

    mae_horaire = {}
    mae_journalier = {}
    ic_horaire = {}
    ic_journalier = {}

    for bassin, c in CENTRES.items():
        print(f"\n>> CENTRE : {c['name'].upper()}")
        water_h = load_water(c["file_hourly"])
        weather = load_weather(c["file_bulletins"])

        # Calcul CV Horaire
        h_horizons, h_maes, h_low, h_high = evaluer_cv_horaire(water_h)
        mae_horaire[bassin] = (c["name"], h_horizons, h_maes)
        ic_horaire[bassin] = (c["name"], h_horizons, h_low, h_high)

        # Calcul CV Journalier (avec input horaire nettoyé et features J-1, J-2)
        d_horizons, d_maes, d_low, d_high = evaluer_cv_journalier(water_h, weather)
        mae_journalier[bassin] = (c["name"], d_horizons, d_maes)
        ic_journalier[bassin] = (c["name"], d_horizons, d_low, d_high)

    print("\n" + "=" * 70)
    print("GÉNÉRATION DES DEUX GRAPHIQUES UNIQUES")
    print("=" * 70)

    # 1. Graphique MAE des 3 centres (traits continus & échelles affinées)
    tracer_graphique_mae(mae_horaire, mae_journalier)

    # 2. Graphique des intervalles de confiance centrés sur 0
    tracer_graphique_ic_zero(ic_horaire, ic_journalier)

    # 3. Graphique du montant absolu des coefficients selon le centre
    tracer_graphique_coefficients()

    print("\n" + "=" * 70)
    print("FIN DE GÉNÉRATION DES GRAPHIQUES")
    print("=" * 70)


if __name__ == "__main__":
    main()
