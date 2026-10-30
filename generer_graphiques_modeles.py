"""
generer_graphiques_modeles.py
-----------------------------
Script d'évaluation et de génération des graphiques de performance des modèles TMPE :
1. Graphique horaire : MAE et corridor d'incertitude 95 % (H+1 à H+48).
2. Graphique journalier : MAE et corridor d'incertitude 95 % (J+1 à J+7).
3. Heatmap du profil diurne : variations thermiques (24h x 12 mois).

Usage :
    python generer_graphiques_modeles.py [--bassin MARNE] [--output-dir ./figures] [--labo-dir <chemin>]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Résolution des chemins dans le dépôt et localisation du dossier de référence
DOSSIER_REPO = Path(__file__).resolve().parent
RACINE_PROJETS = DOSSIER_REPO.parent


def trouver_chemin_labo_defaut() -> Path:
    """Recherche automatique du dossier labo de référence dans les dossiers voisins."""
    candidats = [DOSSIER_REPO / "labo", RACINE_PROJETS / "labo"]
    for d in RACINE_PROJETS.iterdir():
        if d.is_dir() and (d / "labo" / "reference.py").exists():
            candidats.append(d / "labo")
    for c in candidats:
        if (c / "reference.py").exists():
            return c
    return DOSSIER_REPO / "labo"


CHEMIN_LABO_DEFAUT = trouver_chemin_labo_defaut()

if str(DOSSIER_REPO) not in sys.path:
    sys.path.insert(0, str(DOSSIER_REPO))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from turb_cot_forecast.services.hourly.build_models_hourly import BuildModelsWaterTempHourly
from turb_cot_forecast.services.daily.build_models_daily import BuildModelsWaterTempDaily
from turb_cot_forecast.utils.utils import daily_features, hourly_forecast, diurnal_offset


def charger_modules_labo(chemin_labo: Path):
    """Charge dynamiquement les modules de référence et garde-fous."""
    if not chemin_labo.exists() or not (chemin_labo / "reference.py").exists():
        raise FileNotFoundError(
            f"Modules de référence introuvables dans {chemin_labo}. "
            f"Spécifiez son emplacement avec --labo-dir."
        )
    if str(chemin_labo) not in sys.path:
        sys.path.insert(0, str(chemin_labo))
    import reference as ref
    import garde_fou as gf
    return ref, gf


def evaluer_et_tracer_horaire(bassin: str, dossier_sortie: Path, ref, gf) -> dict:
    """Évalue le modèle horaire sur test (H+1 à H+48) et génère le graphique."""
    print(f"[{bassin}] Évaluation du modèle horaire...")
    p = ref.parametres(bassin)
    objets = gf.objets_eau(bassin, p["TAG_TEMPERATURE_HORAIRE"])
    regles_h = gf.regles(p, "h")

    # Construction du modèle horaire
    builder = BuildModelsWaterTempHourly(objets, cleaning=regles_h, train_cut="2024-07-01")
    modele = builder.build_pipeline()

    profil = np.array(modele["models"]["diurnal_profile"])
    # Série nettoyée complète
    serie_complete = ref.nettoie(ref.serie_csv(bassin, p["TAG_TEMPERATURE_HORAIRE"], "h"), p, "h")
    serie_test = serie_complete.loc["2024-07-01":]

    horizons = list(range(1, 49))
    maes = []
    ci_lows = []
    ci_highs = []

    for h in horizons:
        # Origines valides où l'observation à t et la cible à t+h existent
        valides = serie_test.dropna()
        cibles_idx = valides.index + pd.Timedelta(hours=h)
        masque = cibles_idx.isin(serie_test.index) & serie_test.reindex(cibles_idx).notna()

        origines_h = valides.index[masque]
        y_reel = serie_test.loc[origines_h + pd.Timedelta(hours=h)].to_numpy()
        y_pred = hourly_forecast(serie_test, profil, origines_h, horizon=h)

        residus = y_reel - y_pred
        mae = float(np.nanmean(np.abs(residus)))
        q_low = float(np.nanquantile(residus, 0.025))
        q_high = float(np.nanquantile(residus, 0.975))

        maes.append(mae)
        ci_lows.append(q_low)
        ci_highs.append(q_high)

    # Tracé
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.plot(horizons, maes, color="#0055A5", linewidth=2.5, label="MAE (°C)", marker="o", markersize=3)
    ax.fill_between(
        horizons,
        [m + l for m, l in zip(maes, ci_lows)],
        [m + h for m, h in zip(maes, ci_highs)],
        color="#0055A5",
        alpha=0.15,
        label="Intervale de 95 %",
    )

    # Lignes repères (H+24, H+36, H+48)
    for h_rep in [24, 36, 48]:
        ax.axvline(h_rep, color="gray", linestyle="--", alpha=0.5, linewidth=1)

    ax.set_title(f"Performance du Modèle Horaire TMPE - {bassin} (H+1 à H+48)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Horizon de prévision (heures)", fontsize=11)
    ax.set_ylabel("Erreur absolue moyenne (°C)", fontsize=11)
    ax.set_xlim(1, 48)
    ax.set_ylim(0, max(maes) * 1.3)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=10)

    fichier_sortie = dossier_sortie / "graphique_horaire_mae_ci.png"
    fig.tight_layout()
    fig.savefig(fichier_sortie)
    plt.close(fig)
    print(f"  -> Graphique horaire enregistré : {fichier_sortie}")

    return {
        "profil": profil,
        "maes": dict(zip(horizons, maes)),
        "ci_lows": dict(zip(horizons, ci_lows)),
        "ci_highs": dict(zip(horizons, ci_highs)),
    }


def evaluer_et_tracer_journalier(bassin: str, dossier_sortie: Path, ref, gf) -> dict:
    """Évalue le modèle journalier (J+1 à J+7) et génère le graphique."""
    print(f"[{bassin}] Évaluation du modèle journalier...")
    p = ref.parametres(bassin)
    objets_eau = gf.objets_eau(bassin, p["TAG_TEMPERATURE_JOURNALIERE"])
    objets_meteo = gf.objets_bulletins(bassin)
    regles_d = gf.regles(p, "D")

    builder = BuildModelsWaterTempDaily(objets_eau, objets_meteo, cleaning=regles_d, horizon=7)
    modele = builder.build_pipeline()

    # Calcul des prévisions et résidus journaliers
    eau_clean = ref.nettoie(ref.serie_csv(bassin, p["TAG_TEMPERATURE_JOURNALIERE"], "D"), p, "D")
    bulletins = ref.bulletins(bassin)

    horizons = list(range(1, 8))
    maes = []
    ci_lows = []
    ci_highs = []

    for h in horizons:
        features = daily_features(eau_clean, bulletins, horizon=h)
        cible = eau_clean.shift(-h)
        df_h = features.copy()
        df_h["y"] = cible
        df_h = df_h.dropna()

        X = df_h[ref.VARIABLES_JOURNALIERES].to_numpy()
        y = df_h["y"].to_numpy()

        coef = np.array(modele["models"][h - 1]["coef"])
        intercept = float(modele["models"][h - 1]["intercept"])
        y_pred = X @ coef + intercept

        residus = y - y_pred
        mae = float(np.mean(np.abs(residus)))
        q_bounds = modele["quantile_models"][h - 1]

        maes.append(mae)
        ci_lows.append(q_bounds[0])
        ci_highs.append(q_bounds[1])

    # Tracé
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(horizons, maes, color="#D9534F", linewidth=2.5, marker="o", markersize=6, label="MAE (°C)")
    ax.fill_between(
        horizons,
        [m + l for m, l in zip(maes, ci_lows)],
        [m + h for m, h in zip(maes, ci_highs)],
        color="#D9534F",
        alpha=0.15,
        label="Intervale de 95 %",
    )

    ax.set_title(f"Performance du Modèle Journalier TMPE - {bassin} (J+1 à J+7)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Horizon de prévision (jours)", fontsize=11)
    ax.set_ylabel("Erreur absolue moyenne (°C)", fontsize=11)
    ax.set_xticks(horizons)
    ax.set_xticklabels([f"J+{h}" for h in horizons])
    ax.set_ylim(0, max(maes) * 1.3)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=10)

    fichier_sortie = dossier_sortie / "graphique_journalier_mae_ci.png"
    fig.tight_layout()
    fig.savefig(fichier_sortie)
    plt.close(fig)
    print(f"  -> Graphique journalier enregistré : {fichier_sortie}")

    return {
        "maes": dict(zip(horizons, maes)),
        "ci_lows": dict(zip(horizons, ci_lows)),
        "ci_highs": dict(zip(horizons, ci_highs)),
    }


def tracer_heatmap_profil_diurne(profil: np.ndarray, bassin: str, dossier_sortie: Path) -> None:
    """Trace la heatmap du profil diurne ajusté (24h x 12 mois)."""
    print(f"[{bassin}] Tracé de la heatmap diurne...")
    mois_noms = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Aoû", "Sep", "Oct", "Nov", "Déc"]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    vmax = max(abs(profil.min()), abs(profil.max()))
    cax = ax.imshow(
        profil,
        aspect="auto",
        cmap="coolwarm",
        origin="upper",
        vmin=-vmax,
        vmax=vmax,
    )

    ax.set_xticks(range(12))
    ax.set_xticklabels(mois_noms, fontsize=10)
    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=10)

    ax.set_title(f"Profil Diurne Moyen Fit - {bassin} (Écart à la moyenne journalière)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Mois de l'année", fontsize=11)
    ax.set_ylabel("Heure UTC", fontsize=11)

    cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Écart thermique (°C)", fontsize=10)

    fichier_sortie = dossier_sortie / "heatmap_profil_diurne.png"
    fig.tight_layout()
    fig.savefig(fichier_sortie)
    plt.close(fig)
    print(f"  -> Heatmap diurne enregistrée : {fichier_sortie}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Évalue les modèles TMPE et génère les graphiques.")
    parser.add_argument("--bassin", type=str, default="MARNE", choices=["MARNE", "OISE", "SEINE"], help="Nom du bassin")
    parser.add_argument("--output-dir", type=str, default=None, help="Dossier de sortie pour les graphiques")
    parser.add_argument("--labo-dir", type=str, default=None, help="Chemin vers le dossier labo contenant reference.py")
    args = parser.parse_args()

    chemin_labo = Path(args.labo_dir) if args.labo_dir else CHEMIN_LABO_DEFAUT
    ref, gf = charger_modules_labo(chemin_labo)

    if args.output_dir:
        dossier_sortie = Path(args.output_dir)
    else:
        dossier_sortie = DOSSIER_REPO / "figures"

    dossier_sortie.mkdir(parents=True, exist_ok=True)

    print(f"\n=======================================================")
    print(f" Évaluation et Génération des Graphiques TMPE ({args.bassin})")
    print(f"=======================================================\n")

    res_horaire = evaluer_et_tracer_horaire(args.bassin, dossier_sortie, ref, gf)
    res_journalier = evaluer_et_tracer_journalier(args.bassin, dossier_sortie, ref, gf)
    tracer_heatmap_profil_diurne(res_horaire["profil"], args.bassin, dossier_sortie)

    print("\n-------------------------------------------------------")
    print(f" Synthèse des Performances ({args.bassin}) :")
    print("-------------------------------------------------------")
    print("  Horaire :")
    for h in [1, 6, 12, 24, 36, 48]:
        mae = res_horaire["maes"][h]
        low = res_horaire["ci_lows"][h]
        high = res_horaire["ci_highs"][h]
        print(f"    H+{h:02d} : MAE = {mae:.3f} °C | IC 95 % = [{low:+.3f} °C, {high:+.3f} °C]")

    print("\n  Journalier :")
    for j in range(1, 8):
        mae = res_journalier["maes"][j]
        low = res_journalier["ci_lows"][j]
        high = res_journalier["ci_highs"][j]
        print(f"    J+{j}   : MAE = {mae:.3f} °C | IC 95 % = [{low:+.3f} °C, {high:+.3f} °C]")

    print("-------------------------------------------------------\n")
    print(f"Tous les graphiques ont été générés dans : {dossier_sortie}\n")


if __name__ == "__main__":
    main()
