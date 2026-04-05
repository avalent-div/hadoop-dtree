#!/usr/bin/env python3
# mapper.py - Decision Tree MapReduce Mapper
#
# Input  (stdin) : node_id,feat0,feat1,...,feat8,CropLabel
# Output (stdout): node_id|feat_idx\tvalue,CropLabel
#
# Untuk setiap data point di node non-daun, emit nilai setiap fitur
# agar reducer dapat menghitung Gini terbaik per (node, fitur).

import sys
import json
import os


def load_tree(fname: str = "tree.json") -> dict:
    candidates = [
        fname,
        os.path.join(os.getcwd(), fname),
        os.path.join(os.path.dirname(__file__), fname),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    raise FileNotFoundError(f"File '{fname}' tidak ditemukan di: {candidates}")


def main():
    try:
        tree = load_tree()
    except FileNotFoundError as e:
        sys.stderr.write(f"reporter:counter:MapError,TreeNotFound,1\n")
        sys.stderr.write(str(e) + "\n")
        sys.exit(1)

    nodes     = tree["nodes"]
    max_depth = tree["max_depth"]

    n_emitted = 0
    n_skipped = 0

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            parts   = line.split(",")
            node_id = int(parts[0])
            node_key = str(node_id)

            # Lewati node yang tidak ada di tree
            if node_key not in nodes:
                n_skipped += 1
                continue

            node = nodes[node_key]

            # Lewati: daun atau sudah di kedalaman maksimum
            if node["is_leaf"] or node["depth"] >= max_depth:
                n_skipped += 1
                continue

            # parts[1:-1] = fitur, parts[-1] = label
            feats = parts[1:-1]
            label = parts[-1]

            if len(feats) == 0:
                n_skipped += 1
                continue

            # Emit satu baris per fitur
            for i, val in enumerate(feats):
                # Key: node_id|feat_idx  →  val,label
                print(f"{node_id}|{i}\t{val},{label}")
                n_emitted += 1

        except Exception:
            sys.stderr.write("reporter:counter:MapError,ParseError,1\n")

    sys.stderr.write(
        f"reporter:counter:MapStats,Emitted,{n_emitted}\n"
        f"reporter:counter:MapStats,Skipped,{n_skipped}\n"
    )


if __name__ == "__main__":
    main()