# preprocess.py - Ekstrak & encode fitur dari crop_recommendation_dataset.csv
# Jalankan: python preprocess.py crop_recommendation_dataset.csv > data_clean.txt

import sys
import csv
import json


SOIL_ORDER = [
    "Acidic Soil",
    "Alkaline Soil",
    "Loamy Soil",
    "Neutral Soil",
    "Peaty Soil",
]


def preprocess(input_file):
    rows = []
    crop_set = set()
    soil_set = set()

    with open(input_file, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header

        for i, row in enumerate(reader, start=2):
            if len(row) < 10:
                sys.stderr.write(f"[SKIP] baris {i}: kolom kurang\n")
                continue
            try:
                temperature  = float(row[0].strip())
                humidity     = float(row[1].strip())
                rainfall     = float(row[2].strip())
                ph           = float(row[3].strip())
                nitrogen     = float(row[4].strip())
                phosphorous  = float(row[5].strip())
                potassium    = float(row[6].strip())
                carbon       = float(row[7].strip())
                soil         = row[8].strip()
                crop         = row[9].strip()

                rows.append([temperature, humidity, rainfall, ph,
                             nitrogen, phosphorous, potassium, carbon,
                             soil, crop])
                crop_set.add(crop)
                soil_set.add(soil)
            except ValueError as e:
                sys.stderr.write(f"[SKIP] baris {i}: {e}\n")

    # Label encode Soil (urutan tetap supaya konsisten)
    known_soils = [s for s in SOIL_ORDER if s in soil_set]
    extra_soils = sorted(soil_set - set(SOIL_ORDER))
    all_soils   = known_soils + extra_soils
    soil_map    = {s: idx for idx, s in enumerate(all_soils)}

    class_names = sorted(crop_set)

    meta = {
        "feature_names": [
            "Temperature", "Humidity", "Rainfall", "PH",
            "Nitrogen", "Phosphorous", "Potassium", "Carbon", "Soil"
        ],
        "n_features": 9,
        "soil_map": soil_map,
        "class_names": class_names,
        "n_classes": len(class_names),
        "n_records": len(rows),
    }

    with open("meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    sys.stderr.write(
        f"[INFO] {len(rows)} baris | "
        f"{len(all_soils)} jenis tanah | "
        f"{len(class_names)} jenis tanaman\n"
    )
    sys.stderr.write(f"[INFO] Tanah   : {all_soils}\n")
    sys.stderr.write(f"[INFO] Tanaman : {class_names}\n")
    sys.stderr.write(f"[INFO] Disimpan: meta.json\n")

    # Output: Temperature,Humidity,...,SoilEnc,CropLabel
    for r in rows:
        soil_enc = soil_map[r[8]]
        crop     = r[9]
        nums     = r[:8]
        parts    = [f"{v:.8f}" for v in nums] + [str(soil_enc), crop]
        print(",".join(parts))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Penggunaan: python preprocess.py <input.csv>", file=sys.stderr)
        sys.exit(1)
    preprocess(sys.argv[1])