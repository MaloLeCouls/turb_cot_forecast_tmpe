#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Laboratoire d'analyse de la qualité des données extraites (ServO).
Analyse approfondie des 6 datasets de température de l'eau (3 horaires, 3 journaliers)
et des 3 séries météo associées.
"""

import time
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DATASETS_CONFIG = {
    "MARNE_HORAIRE": {
        "tag": "MARNE-UCA-MESURES_HORAIRE_CT-NENO00TT01,37-VALEUR_MOY-B",
        "tag_fonctionnel": "NEUILP124-PE-TMPE-I-H-O",
        "site": "Neuilly-sur-Marne",
        "bassin": "Marne",
        "pas": "horaire",
        "freq": "1h",
    },
    "SEINE_HORAIRE": {
        "tag": "SEINE-UCA-MESURES_HORAIRE_CT-QCGD_AT1.Y1VA.0-VALEUR_MOY-B",
        "tag_fonctionnel": "CHOISP122-PE-TMPE-I-H-O",
        "site": "Choisy-le-Roi",
        "bassin": "Seine",
        "pas": "horaire",
        "freq": "1h",
    },
    "OISE_HORAIRE": {
        "tag": "OISE-UCA-HIST_LT_HOR_ANA-QESASAT07.1469-V-FLAG1-B",
        "tag_fonctionnel": "SEGURAEB-SA-TMPE-I-H-O",
        "site": "Ségur",
        "bassin": "Oise",
        "pas": "horaire",
        "freq": "1h",
    },
    "MARNE_JOUR": {
        "tag": "MARNE-TVAL-VALN-VALA-NEUILPC    PP010TEM   C -V",
        "tag_fonctionnel": "NEUILPEB-PP010-TMPE-I-J-MOY-V",
        "site": "Neuilly-sur-Marne",
        "bassin": "Marne",
        "pas": "journalier",
        "freq": "1D",
    },
    "SEINE_JOUR": {
        "tag": "SEINE-TVAL-VALN-VALA-CHOISPC    PP010TEM   C -V",
        "tag_fonctionnel": "CHOISPEB-PP010-TMPE-I-J-MOY-V",
        "site": "Choisy-le-Roi",
        "bassin": "Seine",
        "pas": "journalier",
        "freq": "1D",
    },
    "OISE_JOUR": {
        "tag": "OISE-TVAL-VALN-VALA-OISE ASEGUR     TEM   C -V",
        "tag_fonctionnel": "SEGURAEB-SA-TMPE-I-J-MOY-V",
        "site": "Ségur",
        "bassin": "Oise",
        "pas": "journalier",
        "freq": "1D",
    },
}

METEO_CONFIG = {
    "METEO_MARNE": {"tag": "ZE-ZEM-TMPA-Y-J-MOY-Y", "site": "Neuilly (Marne)", "pas": "journalier", "freq": "1D"},
    "METEO_SEINE": {"tag": "ZE-ZES-TMPA-Y-J-MOY-Y", "site": "Choisy (Seine)", "pas": "journalier", "freq": "1D"},
    "METEO_OISE": {"tag": "ZE-ZEO-TMPA-Y-J-MOY-Y", "site": "Ségur (Oise)", "pas": "journalier", "freq": "1D"},
}


def analyze_series(df_tag: pd.DataFrame, cfg: dict) -> dict:
    t0 = time.perf_counter()
    res = {}
    res["nom"] = cfg.get("tag_fonctionnel", cfg["tag"])
    res["tag_technique"] = cfg["tag"]
    res["site"] = cfg["site"]
    res["pas"] = cfg.get("pas", "journalier")
    res["total_brut"] = len(df_tag)

    # 1. Non-numériques & Bad Data
    is_bad_data = df_tag["value_raw"].str.strip().str.upper() == "BAD DATA"
    res["nb_bad_data"] = int(is_bad_data.sum())

    # Conversion numérique
    clean_val = df_tag["value_raw"].str.replace(",", ".").str.strip()
    numeric_series = pd.to_numeric(clean_val, errors="coerce")
    res["nb_non_convertibles_hors_bad"] = int((numeric_series.isna() & (~is_bad_data)).sum())

    # Parsing dates
    timestamps = pd.to_datetime(df_tag["timestamp"], errors="coerce")
    df_clean = pd.DataFrame({
        "timestamp": timestamps,
        "valeur": numeric_series
    }).dropna(subset=["timestamp"])

    res["date_min"] = str(df_clean["timestamp"].min())
    res["date_max"] = str(df_clean["timestamp"].max())
    res["duree_annees"] = round((df_clean["timestamp"].max() - df_clean["timestamp"].min()).days / 365.25, 2)

    # Dédoublonnage
    nb_doublons = df_clean.duplicated(subset=["timestamp"], keep=False).sum()
    res["nb_doublons_timestamp"] = int(nb_doublons)
    df_clean = df_clean.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")

    # 2. Gestion de la grille temporelle selon le pas (horaire vs journalier)
    if cfg.get("pas") == "journalier":
        # Les séries TVAL sont horodatées en UTC à 23h (hiver) ou 22h (été) = minuit local
        # On normalise sur la date locale : UTC + 2h -> date calendaire
        df_clean["date_ref"] = (df_clean["timestamp"] + pd.Timedelta(hours=2)).dt.floor("D")
        df_clean = df_clean.drop_duplicates(subset=["date_ref"], keep="last").set_index("date_ref")

        start_date = df_clean.index.min()
        end_date = df_clean.index.max()
        full_idx = pd.date_range(start=start_date, end=end_date, freq="1D")
        res["note_horodatage"] = "Normalisé sur date calendaire locale (correction du décalage UTC 22h/23h été/hiver)"
    else:
        df_clean = df_clean.set_index("timestamp")
        start_date = df_clean.index.min().floor("h")
        end_date = df_clean.index.max().floor("h")
        full_idx = pd.date_range(start=start_date, end=end_date, freq="1h")
        res["note_horodatage"] = "Grille horaire ronde stricte"

    res["nb_points_theoriques"] = len(full_idx)
    res["nb_points_presents"] = len(df_clean)

    # Reindex sur la grille complète
    df_grid = df_clean.reindex(full_idx)
    missing_series = df_grid["valeur"].isna()
    res["nb_manquants_grille"] = int(missing_series.sum())
    res["taux_manquants_pct"] = round(100.0 * missing_series.sum() / len(full_idx), 2)
    res["taux_completude_pct"] = round(100.0 - res["taux_manquants_pct"], 2)

    # Analyse des blocs de trous (gaps)
    gap_lengths = []
    if missing_series.any():
        is_nan = missing_series.astype(int)
        blocks = (is_nan != is_nan.shift()).cumsum()
        gap_sizes = is_nan.groupby(blocks).sum()
        gap_sizes = gap_sizes[gap_sizes > 0]
        gap_lengths = gap_sizes.tolist()

    if gap_lengths:
        res["nb_episodes_trous"] = len(gap_lengths)
        res["trou_max_unites"] = int(max(gap_lengths))
        res["trou_moyen_unites"] = round(float(np.mean(gap_lengths)), 1)
        res["trous_1_pas"] = int(sum(1 for g in gap_lengths if g == 1))
        res["trous_courts_2_a_6"] = int(sum(1 for g in gap_lengths if 2 <= g <= 6))
        res["trous_moyens_7_a_24"] = int(sum(1 for g in gap_lengths if 7 <= g <= 24))
        res["trous_longs_gt_24"] = int(sum(1 for g in gap_lengths if g > 24))
    else:
        res["nb_episodes_trous"] = 0
        res["trou_max_unites"] = 0
        res["trou_moyen_unites"] = 0
        res["trous_1_pas"] = 0
        res["trous_courts_2_a_6"] = 0
        res["trous_moyens_7_a_24"] = 0
        res["trous_longs_gt_24"] = 0

    # 3. Statistiques et seuils sur valeurs physiques
    valid_vals = df_clean["valeur"].dropna()
    res["stat_min"] = round(float(valid_vals.min()), 2)
    res["stat_max"] = round(float(valid_vals.max()), 2)
    res["stat_mean"] = round(float(valid_vals.mean()), 2)
    res["stat_median"] = round(float(valid_vals.median()), 2)
    res["stat_std"] = round(float(valid_vals.std()), 2)
    res["stat_q25"] = round(float(valid_vals.quantile(0.25)), 2)
    res["stat_q75"] = round(float(valid_vals.quantile(0.75)), 2)

    # Seuils physiques spécifiques
    res["nb_negatifs"] = int((valid_vals < 0.0).sum())
    res["nb_quasi_zero_0_a_05"] = int(((valid_vals >= 0.0) & (valid_vals < 0.5)).sum())
    res["nb_surchauffe_gt_35"] = int((valid_vals > 35.0).sum())
    res["nb_hors_bornes_larges_moins10_50"] = int(((valid_vals < -10.0) | (valid_vals > 50.0)).sum())

    # 4. Capteurs figés (Flatlines)
    diff = valid_vals.diff().ne(0)
    run_lengths = valid_vals.groupby(diff.cumsum()).transform("size")
    if cfg.get("pas") == "horaire":
        res["nb_valeurs_flatline_gt_24h"] = int((run_lengths >= 24).sum())
        res["nb_valeurs_flatline_gt_48h"] = int((run_lengths >= 48).sum())
        res["flatline_max_consecutif"] = int(run_lengths.max()) if len(run_lengths) > 0 else 0
    else:
        res["nb_valeurs_flatline_gt_5j"] = int((run_lengths >= 5).sum())
        res["flatline_max_consecutif"] = int(run_lengths.max()) if len(run_lengths) > 0 else 0

    # 5. Spikes et dynamique (|Delta T|)
    time_diff = valid_vals.index.to_series().diff()
    expected_delta = pd.Timedelta(hours=1) if cfg.get("pas") == "horaire" else pd.Timedelta(days=1)
    consecutive_mask = time_diff == expected_delta
    val_diff = (valid_vals.diff()).abs()
    consecutive_jumps = val_diff[consecutive_mask]

    res["jump_max"] = round(float(consecutive_jumps.max()), 2) if len(consecutive_jumps) > 0 else 0.0

    if cfg.get("pas") == "horaire":
        res["sauts_gt_1C"] = int((consecutive_jumps > 1.0).sum())
        res["sauts_gt_2C"] = int((consecutive_jumps > 2.0).sum())
        res["sauts_gt_3C"] = int((consecutive_jumps > 3.0).sum())
    else:
        res["sauts_gt_2C"] = int((consecutive_jumps > 2.0).sum())
        res["sauts_gt_4C"] = int((consecutive_jumps > 4.0).sum())

    # Filtre Hampel (médiane mobile 7 pas)
    rolling_med = df_grid["valeur"].rolling(window=7, center=True, min_periods=3).median()
    rolling_mad = (df_grid["valeur"] - rolling_med).abs().rolling(window=7, center=True, min_periods=3).median() * 1.4826
    diff_from_med = (df_grid["valeur"] - rolling_med).abs()
    is_hampel_outlier = (diff_from_med > 3 * rolling_mad) & (diff_from_med > 0.5)
    res["nb_hampel_spikes"] = int(is_hampel_outlier.sum())

    t1 = time.perf_counter()
    res["temps_analyse_ms"] = round((t1 - t0) * 1000, 1)
    return res


def run_laboratory(csv_path: str):
    t_global_start = time.perf_counter()

    t_load_start = time.perf_counter()
    df_raw = pd.read_csv(
        csv_path,
        sep=";",
        header=None,
        names=["tag", "timestamp", "value_raw"],
        dtype=str,
        engine="c"
    )
    t_load_end = time.perf_counter()
    load_time_ms = (t_load_end - t_load_start) * 1000

    results_water = {}
    for key, cfg in DATASETS_CONFIG.items():
        tag = cfg["tag"]
        sub_df = df_raw[df_raw["tag"] == tag].copy()
        audit = analyze_series(sub_df, cfg)
        results_water[key] = audit

    results_meteo = {}
    for key, cfg in METEO_CONFIG.items():
        tag = cfg["tag"]
        sub_df = df_raw[df_raw["tag"] == tag].copy()
        audit = analyze_series(sub_df, cfg)
        results_meteo[key] = audit

    t_global_end = time.perf_counter()
    total_time_ms = (t_global_end - t_global_start) * 1000

    output_json_path = Path(__file__).resolve().parent / "rapport_qualite_donnees.json"
    full_report = {
        "metadata": {
            "csv_path": csv_path,
            "total_rows": len(df_raw),
            "execution_time_ms": round(total_time_ms, 1),
            "load_time_ms": round(load_time_ms, 1),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "eau": results_water,
        "meteo": results_meteo
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    return full_report


if __name__ == "__main__":
    csv_file = r"C:\Users\le-couls\Downloads\EXTRACTION_TMPE_METEO_GLOBAL_2010_NOW_134380876875845061_lot1.csv"
    rep = run_laboratory(csv_file)
    print("Analyse terminee en", rep["metadata"]["execution_time_ms"], "ms")
