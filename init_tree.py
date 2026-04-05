# init_tree.py - Inisialisasi struktur pohon keputusan (tree.json)
# Jalankan: python init_tree.py [max_depth]

import sys
import json


def init_tree(max_depth: int = 5):
    tree = {
        "max_depth": max_depth,
        "next_id": 1,
        "nodes": {
            "0": {
                "id": 0,
                "depth": 0,
                "feature": None,
                "threshold": None,
                "left": None,
                "right": None,
                "label": None,
                "is_leaf": False,
            }
        },
    }

    with open("tree.json", "w") as f:
        json.dump(tree, f, indent=2)

    print(f"[INFO] Tree diinisialisasi: max_depth={max_depth}")
    print(f"[INFO] Disimpan: tree.json")


if __name__ == "__main__":
    max_depth = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    init_tree(max_depth)