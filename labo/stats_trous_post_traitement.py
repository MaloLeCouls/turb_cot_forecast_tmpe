"""Analyse détaillée post-traitement :
1. Décompte des lignes enlevées / masquées par chaque étape de prétraitement (out-of-range, near-zero, spikes, flatline).
2. Statistiques exhaustives sur les trous (gaps) post-traitement : nombre, durée moyenne/médiane/max, distribution des durées.
"""
import json
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.utils.utils import (
    HOURLY_CLEANING,
    DAILY_CLEANING,
    WaterTempCleaning,
    flag_flatline,
    flag_near_zero,
    flag_out_of_range,
    flag_spikes,
    clean_water_temp,
    water_temp_to_series,
)

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_DIR = Path("data_json")

SERIES = [
    {
        "center": "Marne (Neuilly)",
        "freq": "h",
        "freq_label": "Horaire",
        "file": DATA_DIR / "marne" / "NEUILP124-PE-TMPE-I-H-O.json",
        "cleaning": HOURLY_CLEANING,
        "time_unit": "heures",
    },
    {
        "center": "Seine (Choisy)",
        "freq": "h",
        "freq_label": "Horaire",
        "file": DATA_DIR / "seine" / "CHOISP122-PE-TMPE-I-H-O.json",
        "cleaning": HOURLY_CLEANING,
        "time_unit": "heures",
    },
    {
        "center": "Oise (Ségur)",
        "freq": "h",
        "freq_label": "Horaire",
        "file": DATA_DIR / "oise" / "SEGURAEB-SA-TMPE-I-H-O.json",
        "cleaning": HOURLY_CLEANING,
        "time_unit": "heures",
    },
    {
        "center": "Marne (Neuilly)",
        "freq": "D",
        "freq_label": "Journalier",
        "file": DATA_DIR / "marne" / "NEUILPEB-PP010-TMPE-I-J-MOY-V.json",
        "cleaning": DAILY_CLEANING,
        "time_unit": "jours",
    },
    {
        "center": "Seine (Choisy)",
        "freq": "D",
        "freq_label": "Journalier",
        "file": DATA_DIR / "seine" / "CHOISPEB-PP010-TMPE-I-J-MOY-V.json",
        "cleaning": DAILY_CLEANING,
        "time_unit": "jours",
    },
    {
        "center": "Oise (Ségur)",
        "freq": "D",
        "freq_label": "Journalier",
        "file": DATA_DIR / "oise" / "SEGURAEB-SA-TMPE-I-J-MOY-V.json",
        "cleaning": DAILY_CLEANING,
        "time_unit": "jours",
    },
]

def load_objects(filepath: Path) -> list[WaterTemp]:
    with open(filepath, "r", encoding="utf-8") as f:
        records = json.load(f)
    return [
        WaterTemp(
            measure_timestamp=datetime.fromisoformat(r["measure_timestamp"]),
            value=float(r["value"]) if r["value"] is not None else float("nan"),
        )
        for r in records
    ]

def analyze_gap_sequences(series: pd.Series, unit: str):
    is_na = series.isna()
    if not is_na.any():
        return {
            "nb_trous": 0,
            "total_manquant": 0,
            "moyenne": 0.0,
            "mediane": 0.0,
            "max": 0,
            "max_debut": None,
            "max_fin": None,
            "durations": [],
        }

    # Identifie chaque segment contigu de True / False de manière unique
    blocks = (is_na != is_na.shift(1, fill_value=False)).cumsum()
    # On isole uniquement les blocs de NaN
    nan_blocks = blocks[is_na]
    
    # Tailles de chaque bloc
    gap_sizes = nan_blocks.value_counts()
    durations = gap_sizes.tolist()
    nb_trous = len(durations)
    total_manquant = int(is_na.sum())

    # Trouver le trou max et ses dates exactes
    max_block_id = gap_sizes.idxmax()
    idx_max = series[blocks == max_block_id].index
    max_len = len(idx_max)
    max_debut = idx_max[0]
    max_fin = idx_max[-1]

    return {
        "nb_trous": nb_trous,
        "total_manquant": total_manquant,
        "moyenne": float(np.mean(durations)),
        "mediane": float(np.median(durations)),
        "max": int(max_len),
        "max_debut": max_debut,
        "max_fin": max_fin,
        "durations": durations,
    }

def main():
    print("=" * 90)
    print("ANALYSE DÉTAILLÉE : IMPACT DU PRÉTRAITEMENT & STATISTIQUES DES TROUS")
    print("=" * 90)

    for item in SERIES:
        center = item["center"]
        freq_lbl = item["freq_label"]
        freq = item["freq"]
        filepath = item["file"]
        cleaning = item["cleaning"]
        unit = item["time_unit"]

        print("\n" + "#" * 90)
        print(f"SERIE : {center.upper()} [{freq_lbl.upper()}] - {filepath.name}")
        print("#" * 90)

        # 1. Chargement & mise en grille brute
        objects = load_objects(filepath)
        raw_series = water_temp_to_series(objects, freq=freq)
        total_grid = len(raw_series)
        initial_nans = int(raw_series.isna().sum())
        initial_valids = total_grid - initial_nans

        print(f"\n1. GRILLE TEMPORELLE INITIALE :")
        print(f"   - Période couverte        : du {raw_series.index.min()} au {raw_series.index.max()}")
        print(f"   - Nombre total de pas ({unit}) : {total_grid:,}")
        print(f"   - Valeurs valides brutes  : {initial_valids:,} ({initial_valids / total_grid * 100:.2f}%)")
        print(f"   - Valeurs manquantes brutes: {initial_nans:,} ({initial_nans / total_grid * 100:.2f}%)")

        # 2. Décompte étape par étape
        s = raw_series.copy()

        # Étape 1 : Hors plage [min_c, max_c]
        mask_range = flag_out_of_range(s, cleaning.min_c, cleaning.max_c)
        nb_range = int(mask_range.sum())
        s1 = s.mask(mask_range)

        # Étape 2 : Quasi-zéros (< near_zero_c)
        mask_zero = flag_near_zero(s1, cleaning.near_zero_c)
        nb_zero = int(mask_zero.sum())
        s2 = s1.mask(mask_zero)

        # Étape 3 : Spikes
        if cleaning.spike_guard:
            mask_spikes = flag_spikes(s2, cleaning.spike_dev_c, cleaning.spike_jump_c, cleaning.spike_window)
            nb_spikes = int(mask_spikes.sum())
            s3 = s2.mask(mask_spikes)
        else:
            nb_spikes = 0
            s3 = s2.copy()

        # Étape 4 : Flatlines
        mask_flat = flag_flatline(s3, cleaning.flatline_min_run)
        nb_flat = int(mask_flat.sum())
        s_clean = s3.mask(mask_flat)

        total_cleaned_out = nb_range + nb_zero + nb_spikes + nb_flat
        final_valids = int(s_clean.notna().sum())
        final_nans = int(s_clean.isna().sum())

        print(f"\n2. DÉCOMPTE DES LIGNES ÉLIMINÉES PAR ÉTAPE DE PRÉTRAITEMENT :")
        print(f"   a. Hors plage physique [{cleaning.min_c}, {cleaning.max_c}] °C : {nb_range:>6,} lignes éliminées")
        print(f"   b. Quasi-zéros (< {cleaning.near_zero_c} °C)                   : {nb_zero:>6,} lignes éliminées")
        if cleaning.spike_guard:
            print(f"   c. Pics & sauts anormaux (Hampel/Jump)        : {nb_spikes:>6,} lignes éliminées")
        else:
            print(f"   c. Pics & sauts anormaux                      : Désactivé (mode journalier)")
        print(f"   d. Capteur figé / Flatlines (>= {cleaning.flatline_min_run} {unit})      : {nb_flat:>6,} lignes éliminées")
        print(f"   ------------------------------------------------------------------------")
        print(f"   TOTAL ANOMALIES MASQUÉES EN NaN               : {total_cleaned_out:>6,} lignes ({total_cleaned_out / total_grid * 100:.3f}% de la série)")
        print(f"   POINTS VALIDES FINAUX POST-TRAITEMENT         : {final_valids:>6,} ({final_valids / total_grid * 100:.2f}%)")
        print(f"   POINTS NaN TOTAUX POST-TRAITEMENT             : {final_nans:>6,} ({final_nans / total_grid * 100:.2f}%)")

        # 3. Statistiques des trous post-traitement
        gap_stats = analyze_gap_sequences(s_clean, unit)
        print(f"\n3. STATISTIQUES DES TROUS POST-TRAITEMENT (GAPS CONSÉCUTIFS) :")
        print(f"   - Nombre total d'épisodes de trous : {gap_stats['nb_trous']:,}")
        print(f"   - Durée cumulée manquante          : {gap_stats['total_manquant']:,} {unit} ({gap_stats['total_manquant'] / total_grid * 100:.2f}% du temps)")
        if gap_stats['nb_trous'] > 0:
            print(f"   - Durée moyenne d'un trou          : {gap_stats['moyenne']:.1f} {unit}")
            print(f"   - Durée médiane d'un trou          : {gap_stats['mediane']:.1f} {unit}")
            print(f"   - Trou le plus long                : {gap_stats['max']:,} {unit} (du {gap_stats['max_debut']} au {gap_stats['max_fin']})")

            # Répartition par tranches
            durs = pd.Series(gap_stats['durations'])
            print(f"\n   Répartition des durées de trous :")
            if freq == "h":
                b1 = (durs == 1).sum()
                b2_6 = ((durs >= 2) & (durs <= 6)).sum()
                b7_24 = ((durs >= 7) & (durs <= 24)).sum()
                b24_168 = ((durs > 24) & (durs <= 168)).sum()
                b_gt_week = (durs > 168).sum()
                print(f"     * Micro-trous (1 heure)          : {b1:>4,} ({b1 / len(durs) * 100:5.1f}%) -> {durs[durs == 1].sum():>6,} heures")
                print(f"     * Courts (2 à 6 heures)          : {b2_6:>4,} ({b2_6 / len(durs) * 100:5.1f}%) -> {durs[(durs >= 2) & (durs <= 6)].sum():>6,} heures")
                print(f"     * Moyens (7 à 24 heures / 1 jour): {b7_24:>4,} ({b7_24 / len(durs) * 100:5.1f}%) -> {durs[(durs >= 7) & (durs <= 24)].sum():>6,} heures")
                print(f"     * Longs (1 à 7 jours)            : {b24_168:>4,} ({b24_168 / len(durs) * 100:5.1f}%) -> {durs[(durs > 24) & (durs <= 168)].sum():>6,} heures")
                print(f"     * Majeurs (> 7 jours)            : {b_gt_week:>4,} ({b_gt_week / len(durs) * 100:5.1f}%) -> {durs[durs > 168].sum():>6,} heures")
            else:
                b1 = (durs == 1).sum()
                b2_3 = ((durs >= 2) & (durs <= 3)).sum()
                b4_7 = ((durs >= 4) & (durs <= 7)).sum()
                b_gt_7 = (durs > 7).sum()
                print(f"     * 1 jour isolé                   : {b1:>4,} ({b1 / len(durs) * 100:5.1f}%) -> {durs[durs == 1].sum():>4,} jours")
                print(f"     * Courts (2 à 3 jours)           : {b2_3:>4,} ({b2_3 / len(durs) * 100:5.1f}%) -> {durs[(durs >= 2) & (durs <= 3)].sum():>4,} jours")
                print(f"     * Moyens (4 à 7 jours)           : {b4_7:>4,} ({b4_7 / len(durs) * 100:5.1f}%) -> {durs[(durs >= 4) & (durs <= 7)].sum():>4,} jours")
                print(f"     * Longs (> 7 jours)              : {b_gt_7:>4,} ({b_gt_7 / len(durs) * 100:5.1f}%) -> {durs[durs > 7].sum():>4,} jours")

if __name__ == "__main__":
    main()
