# build_tree.py - Perbarui tree.json dengan split terbaik dari output reducer
#
# Jalankan: python build_tree.py tree.json splits_raw.txt data_assigned.txt
#
# Logika:
#   1. Baca splits_raw.txt  → untuk setiap node, pilih fitur dengan Gini terkecil
#   2. Baca data_assigned.txt → hitung distribusi kelas per node (dan calon anak)
#   3. Perbarui tree.json   → tambah node anak, tandai daun jika perlu

import sys
import json
from collections import defaultdict


MIN_SAMPLES_SPLIT = 5   # node dengan data ≤ nilai ini → langsung jadi daun
GINI_THRESHOLD    = 1e-9  # Gini ≈ 0 → node sudah murni (pure)


def majority_class(counts: dict) -> str:
    if not counts:
        return "unknown"
    return max(counts, key=counts.get)


def class_counts(data_list: list) -> dict:
    c = defaultdict(int)
    for _, lbl in data_list:
        c[lbl] += 1
    return dict(c)


def main():
    if len(sys.argv) < 4:
        print(
            "Penggunaan: python build_tree.py tree.json splits_raw.txt data_assigned.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    tree_file          = sys.argv[1]
    splits_file        = sys.argv[2]
    data_assigned_file = sys.argv[3]

    # ── Baca tree ───────────────────────────────────────────────────────────────
    with open(tree_file) as f:
        tree = json.load(f)

    nodes     = tree["nodes"]
    max_depth = tree["max_depth"]
    next_id   = tree["next_id"]

    # ── Baca splits: pilih fitur terbaik (Gini min) per node ───────────────────
    # splits_raw.txt format: node_id \t feat_idx,threshold,gini
    node_best_split = {}   # node_id (int) → (feat_idx, threshold, gini)

    with open(splits_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                node_str, rest = line.split("\t", 1)
                node_id_int    = int(node_str)
                parts          = rest.split(",")
                feat_idx   = int(parts[0])
                threshold  = float(parts[1])
                gini_val   = float(parts[2])

                if (node_id_int not in node_best_split or
                        gini_val < node_best_split[node_id_int][2]):
                    node_best_split[node_id_int] = (feat_idx, threshold, gini_val)
            except Exception as e:
                sys.stderr.write(f"[WARN] splits parse error: {e} | {line[:80]}\n")

    # ── Baca data_assigned: distribusi kelas per node ──────────────────────────
    # data_assigned format: node_id,feat0,...,feat8,label
    node_data = defaultdict(list)   # node_id → list of (features_list, label)

    with open(data_assigned_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                parts   = line.split(",")
                node_id = int(parts[0])
                feats   = [float(x) for x in parts[1:-1]]
                label   = parts[-1]
                node_data[node_id].append((feats, label))
            except Exception as e:
                sys.stderr.write(f"[WARN] assign parse error: {e}\n")

    # ── Terapkan split ke tree ─────────────────────────────────────────────────
    # Simpan daftar node yang SUDAH ADA sebelum iterasi ini
    pre_existing_nodes = set(nodes.keys())

    splits_applied = 0
    leaves_created = 0

    for node_id_int, (feat_idx, threshold, gini_val) in node_best_split.items():
        node_key = str(node_id_int)

        if node_key not in nodes:
            sys.stderr.write(f"[WARN] node {node_id_int} tidak ada di tree\n")
            continue

        node = nodes[node_key]

        if node["is_leaf"]:
            continue

        data  = node_data.get(node_id_int, [])
        total = len(data)

        counts = class_counts(data)

        # Kondisi daun: data terlalu sedikit atau sudah murni
        if total <= MIN_SAMPLES_SPLIT or gini_val < GINI_THRESHOLD:
            node["is_leaf"] = True
            node["label"]   = majority_class(counts)
            leaves_created += 1
            continue

        # Bagi data ke kiri (≤ threshold) dan kanan (> threshold)
        left_data  = [(f, l) for f, l in data if f[feat_idx] <= threshold]
        right_data = [(f, l) for f, l in data if f[feat_idx] > threshold]

        # Jangan split jika salah satu sisi kosong
        if not left_data or not right_data:
            node["is_leaf"] = True
            node["label"]   = majority_class(counts)
            leaves_created += 1
            continue

        left_counts  = class_counts(left_data)
        right_counts = class_counts(right_data)

        child_depth    = node["depth"] + 1
        is_leaf_child  = (child_depth >= max_depth)
        left_id        = next_id
        right_id       = next_id + 1
        next_id       += 2

        # Update node saat ini
        node["feature"]   = feat_idx
        node["threshold"] = threshold
        node["left"]      = left_id
        node["right"]     = right_id

        # Buat node kiri
        nodes[str(left_id)] = {
            "id":        left_id,
            "depth":     child_depth,
            "feature":   None,
            "threshold": None,
            "left":      None,
            "right":     None,
            "label":     majority_class(left_counts) if is_leaf_child else None,
            "is_leaf":   is_leaf_child,
        }
        # Buat node kanan
        nodes[str(right_id)] = {
            "id":        right_id,
            "depth":     child_depth,
            "feature":   None,
            "threshold": None,
            "left":      None,
            "right":     None,
            "label":     majority_class(right_counts) if is_leaf_child else None,
            "is_leaf":   is_leaf_child,
        }

        splits_applied += 1
        if is_leaf_child:
            leaves_created += 2

    # ── Tandai node LAMA (pre-existing) tanpa split sebagai daun ───────────────
    # Node baru yang baru dibuat di iterasi ini TIDAK diproses di sini
    # (data mereka belum di-assign ke node baru tersebut)
    for node_key, node in nodes.items():
        if node_key not in pre_existing_nodes:
            continue  # node baru, lewati
        node_id_int = int(node_key)
        if not node["is_leaf"] and node["feature"] is None:
            data   = node_data.get(node_id_int, [])
            counts = class_counts(data)
            node["is_leaf"] = True
            node["label"]   = majority_class(counts) if counts else "unknown"
            leaves_created += 1

    tree["next_id"] = next_id

    with open(tree_file, "w") as f:
        json.dump(tree, f, indent=2)

    # ── Ringkasan ──────────────────────────────────────────────────────────────
    total_nodes  = len(nodes)
    total_leaves = sum(1 for n in nodes.values() if n["is_leaf"])
    non_leaves   = total_nodes - total_leaves

    print(f"[INFO] Split diterapkan  : {splits_applied}")
    print(f"[INFO] Total node        : {total_nodes}")
    print(f"[INFO] Node daun         : {total_leaves}")
    print(f"[INFO] Node aktif (perlu split) : {non_leaves}")
    print(f"[INFO] Disimpan: {tree_file}")


if __name__ == "__main__":
    main()