#!/usr/bin/env python3
# reducer.py - Decision Tree MapReduce Reducer
#
# Input  (stdin) : node_id|feat_idx\tvalue,CropLabel   (sudah diurutkan oleh Hadoop)
# Output (stdout): node_id\tfeat_idx,threshold,gini
#
# Untuk setiap grup (node, fitur):
#   - Urutkan data berdasarkan nilai fitur
#   - Hitung Weighted Gini untuk setiap kandidat threshold
#   - Emit threshold terbaik (Gini terendah)

import sys
from collections import defaultdict


# ── Fungsi Gini ────────────────────────────────────────────────────────────────

def gini_impurity(counts: dict) -> float:
    """Hitung Gini impurity dari distribusi kelas."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return 1.0 - sum((v / total) ** 2 for v in counts.values())


def weighted_gini(left: dict, right: dict) -> float:
    """Hitung Weighted Gini untuk split kiri-kanan."""
    n_left  = sum(left.values())
    n_right = sum(right.values())
    n_total = n_left + n_right
    if n_total == 0:
        return 1.0
    return (
        (n_left  / n_total) * gini_impurity(left) +
        (n_right / n_total) * gini_impurity(right)
    )


# ── Cari split terbaik untuk satu grup (node, fitur) ──────────────────────────

def find_best_split(key: str, data: list):
    """
    data: list of (float_value, str_label), akan diurutkan di sini.
    key : 'node_id|feat_idx'
    Emit baris output jika ditemukan split valid.
    """
    if len(data) < 2:
        return

    data.sort(key=lambda x: x[0])
    n = len(data)

    # Mulai dengan semua data di sisi kanan
    left  = defaultdict(int)
    right = defaultdict(int)
    for _, lbl in data:
        right[lbl] += 1

    best_gini   = float("inf")
    best_thresh = None

    for i in range(n - 1):
        val, lbl = data[i]

        # Pindahkan satu data dari kanan ke kiri
        left[lbl]  += 1
        right[lbl] -= 1
        if right[lbl] == 0:
            del right[lbl]

        # Jangan split jika nilai sama dengan berikutnya
        if data[i][0] == data[i + 1][0]:
            continue

        # Threshold = titik tengah antar dua nilai berbeda
        thresh = (data[i][0] + data[i + 1][0]) / 2.0
        g      = weighted_gini(left, right)

        if g < best_gini:
            best_gini   = g
            best_thresh = thresh

    if best_thresh is not None:
        node_id, feat_idx = key.split("|")
        # Output: node_id \t feat_idx,threshold,gini
        print(f"{node_id}\t{feat_idx},{best_thresh:.10f},{best_gini:.10f}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    current_key  = None
    current_data = []

    n_groups   = 0
    n_error    = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            key, rest     = line.split("\t", 1)
            val_str, label = rest.rsplit(",", 1)
            value          = float(val_str)
        except Exception:
            n_error += 1
            sys.stderr.write("reporter:counter:ReduceError,ParseError,1\n")
            continue

        if key == current_key:
            current_data.append((value, label))
        else:
            if current_key is not None:
                find_best_split(current_key, current_data)
                n_groups += 1
            current_key  = key
            current_data = [(value, label)]

    # Proses grup terakhir
    if current_key is not None:
        find_best_split(current_key, current_data)
        n_groups += 1

    sys.stderr.write(
        f"reporter:counter:ReduceStats,Groups,{n_groups}\n"
        f"reporter:counter:ReduceStats,Errors,{n_error}\n"
    )


if __name__ == "__main__":
    main()