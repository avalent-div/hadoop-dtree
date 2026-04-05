# assign.py - Tugaskan setiap data point ke node daun pohon saat ini (langkah lokal)
# Jalankan: python assign.py data_clean.txt tree.json > data_assigned.txt

import sys
import json


def load_tree(tree_file: str) -> dict:
    with open(tree_file) as f:
        return json.load(f)


def traverse(nodes: dict, node_id: int, features: list) -> int:
    """Traversal pohon, kembalikan id node daun untuk data point ini."""
    node = nodes[str(node_id)]

    # Berhenti di daun atau node tanpa split
    if node["is_leaf"] or node["feature"] is None:
        return node_id

    feat_val = features[node["feature"]]
    child_id = node["left"] if feat_val <= node["threshold"] else node["right"]

    # Guard: child belum dibuat
    if child_id is None or str(child_id) not in nodes:
        return node_id

    return traverse(nodes, child_id, features)


def main():
    if len(sys.argv) < 3:
        print("Penggunaan: python assign.py data_clean.txt tree.json", file=sys.stderr)
        sys.exit(1)

    data_file = sys.argv[1]
    tree_file  = sys.argv[2]

    tree  = load_tree(tree_file)
    nodes = tree["nodes"]

    n_total = 0
    n_error = 0

    with open(data_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            try:
                features = [float(x) for x in parts[:-1]]
                label    = parts[-1]
                node_id  = traverse(nodes, 0, features)
                # Format output: node_id,feat0,...,feat8,label
                print(f"{node_id},{line}")
                n_total += 1
            except Exception as e:
                n_error += 1
                sys.stderr.write(f"[SKIP] {e} | {line[:60]}\n")

    sys.stderr.write(
        f"[INFO] Assign selesai: {n_total} records, {n_error} error\n"
    )


if __name__ == "__main__":
    main()