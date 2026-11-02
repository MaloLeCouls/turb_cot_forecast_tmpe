"""Génère de faux bulletins Météo-France (format standard Weather) à partir de la météo réelle observée.
Pour chaque jour T0, un bulletin est émis à 13:00 pour les horizons J+1 à J+8 avec la température réelle du jour cible.
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DATA_DIR = Path("data_json")

WEATHER_TAGS = {
    "marne": {
        "tag": "ZE-ZEM-TMPA-Y-J-MOY-Y",
        "output_file": "meteo_bulletins_marne.json",
        "name": "Marne (station Neuilly)",
    },
    "seine": {
        "tag": "ZE-ZES-TMPA-Y-J-MOY-Y",
        "output_file": "meteo_bulletins_seine.json",
        "name": "Seine (station Choisy)",
    },
    "oise": {
        "tag": "ZE-ZEO-TMPA-Y-J-MOY-Y",
        "output_file": "meteo_bulletins_oise.json",
        "name": "Oise (station Ségur)",
    },
}

def generate_bulletins_for_center(center_key: str, max_horizon_days: int = 8):
    cfg = WEATHER_TAGS[center_key]
    tag = cfg["tag"]
    output_filename = cfg["output_file"]
    input_path = DATA_DIR / center_key / f"{tag}.json"
    output_path = DATA_DIR / center_key / output_filename

    print(f"\nTraitement du centre {cfg['name']} ({input_path.name})...")
    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Création d'une table indexée par date normalisée
    dates_map = {}
    for r in records:
        if r["value"] is not None:
            dt = datetime.fromisoformat(r["measure_timestamp"]).date()
            dates_map[dt] = float(r["value"])

    sorted_dates = sorted(dates_map.keys())
    print(f"  -> {len(sorted_dates):,} dates observées du {sorted_dates[0]} au {sorted_dates[-1]}")

    bulletins = []
    for d in sorted_dates:
        emission_dt = datetime(d.year, d.month, d.day, 13, 0, 0)
        for h in range(1, max_horizon_days + 1):
            target_date = d + timedelta(days=h)
            if target_date in dates_map:
                temp_val = dates_map[target_date]
                target_dt = datetime(target_date.year, target_date.month, target_date.day, 0, 0, 0)
                bulletins.append({
                    "production_timestamp": emission_dt.isoformat(),
                    "measure_timestamp": target_dt.isoformat(),
                    "surface_temperature_celsius_mean": round(temp_val, 2),
                    "surface_temperature_celsius_max": round(temp_val, 2),
                    "precipitation_sum": 0.0,
                })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(bulletins, f, indent=2)

    print(f"  -> {len(bulletins):,} prévisions générées dans {output_path.name} ({output_path.stat().st_size:,} octets)")

def main():
    print("=" * 80)
    print("GÉNÉRATION DES FAUX BULLETINS MÉTÉO-FRANCE À PARTIR DE LA MÉTÉO RÉELLE")
    print("=" * 80)

    for center_key in WEATHER_TAGS:
        generate_bulletins_for_center(center_key, max_horizon_days=8)

    print("\n" + "=" * 80)
    print("GÉNÉRATION TERMINÉE AVEC SUCCÈS")
    print("=" * 80)

if __name__ == "__main__":
    main()

