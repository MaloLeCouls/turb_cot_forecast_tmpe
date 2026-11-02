#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script utilitaire : Découpe le CSV d'extraction ServO en fichiers JSON individuels par tag.
"""

import json
from pathlib import Path
import pandas as pd

TAG_NAMES = {
    # Horaire
    "MARNE-UCA-MESURES_HORAIRE_CT-NENO00TT01,37-VALEUR_MOY-B": "NEUILP124-PE-TMPE-I-H-O",
    "SEINE-UCA-MESURES_HORAIRE_CT-QCGD_AT1.Y1VA.0-VALEUR_MOY-B": "CHOISP122-PE-TMPE-I-H-O",
    "OISE-UCA-HIST_LT_HOR_ANA-QESASAT07.1469-V-FLAG1-B": "SEGURAEB-SA-TMPE-I-H-O",
    # Journalier eau
    "MARNE-TVAL-VALN-VALA-NEUILPC    PP010TEM   C -V": "NEUILPEB-PP010-TMPE-I-J-MOY-V",
    "SEINE-TVAL-VALN-VALA-CHOISPC    PP010TEM   C -V": "CHOISPEB-PP010-TMPE-I-J-MOY-V",
    "OISE-TVAL-VALN-VALA-OISE ASEGUR     TEM   C -V": "SEGURAEB-SA-TMPE-I-J-MOY-V",
    # Météo
    "ZE-ZEM-TMPA-Y-J-MOY-Y": "ZE-ZEM-TMPA-Y-J-MOY-Y",
    "ZE-ZES-TMPA-Y-J-MOY-Y": "ZE-ZES-TMPA-Y-J-MOY-Y",
    "ZE-ZEO-TMPA-Y-J-MOY-Y": "ZE-ZEO-TMPA-Y-J-MOY-Y",
}


def split_csv(csv_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Chargement de {csv_path.name}...")
    df = pd.read_csv(csv_path, sep=";", header=None, names=["tag", "ts", "val"], dtype=str)

    for tag_tech, tag_func in TAG_NAMES.items():
        sub = df[df["tag"] == tag_tech].copy()
        if sub.empty:
            continue
        sub["dt"] = pd.to_datetime(sub["ts"], errors="coerce")
        sub["val_num"] = pd.to_numeric(sub["val"].str.replace(",", "."), errors="coerce")
        sub = sub.dropna(subset=["dt"]).sort_values("dt")

        records = [
            {"measure_timestamp": row.dt.isoformat(), "value": None if pd.isna(row.val_num) else float(row.val_num)}
            for row in sub.itertuples(index=False)
        ]

        out_path = output_dir / f"{tag_func}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        print(f"  -> {out_path.name} ({len(records):,} mesures)")


if __name__ == "__main__":
    csv_file = Path(r"C:\Users\le-couls\Downloads\EXTRACTION_TMPE_METEO_GLOBAL_2010_NOW_134380876875845061_lot1.csv")
    dest_dir = Path(__file__).resolve().parents[1] / "data_json"
    split_csv(csv_file, dest_dir)

