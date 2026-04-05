# predict.py - Prediksi dan evaluasi menggunakan tree.json hasil training
#
# Jalankan: python predict.py tree.json data_clean.txt [predictions.txt]
#
# Output file CSV: true_label,pred_label,status (OK / WRONG)
# Metrik ke stderr: Accuracy, per-class precision/recall

import sys
import json
from collections import defaultdict


def load_tree(tree_file: str) -> dict:
    with open(tree_file) as f:
        return json.load(f)


def traverse(nodes: dict, node_id: int, features: list) -> str:
    """Traversal pohon dan kembalikan label prediksi."""
    node = nodes[str(node_id)]

    if node["is_leaf"] or node["feature"] is None:
        return node["label"] or "unknown"

    val     = features[node["feature"]]
    child   = node["left"] if val <= node["threshold"] else node["right"]

    if child is None or str(child) not in nodes:
        return node["label"] or "unknown"

    return traverse(nodes, child, features)


def print_report(correct: int, total: int,
                 tp: dict, fp: dict, fn: dict, class_names: list,
                 file=sys.stderr):
    """Cetak laporan akurasi dan per-class metrics."""
    sep = "=" * 52
    print(sep, file=file)
    print("  LAPORAN EVALUASI DECISION TREE", file=file)
    print(sep, file=file)
    acc = correct / total * 100 if total > 0 else 0
    print(f"  Total data  : {total}", file=file)
    print(f"  Benar       : {correct}", file=file)
    print(f"  Akurasi     : {acc:.2f}%", file=file)
    print(sep, file=file)
    print(f"  {'Kelas':<20} {'Precision':>10} {'Recall':>8} {'F1':>8}", file=file)
    print("-" * 52, file=file)
    for cls in class_names:
        p_denom = tp[cls] + fp[cls]
        r_denom = tp[cls] + fn[cls]
        precision = tp[cls] / p_denom if p_denom > 0 else 0
        recall    = tp[cls] / r_denom if r_denom > 0 else 0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0)
        print(f"  {cls:<20} {precision:>10.3f} {recall:>8.3f} {f1:>8.3f}", file=file)
    print(sep, file=file)


def main():
    if len(sys.argv) < 3:
        print("Penggunaan: python predict.py tree.json data_clean.txt [output.txt]",
              file=sys.stderr)
        sys.exit(1)

    tree_file  = sys.argv[1]
    data_file  = sys.argv[2]
    out_file   = sys.argv[3] if len(sys.argv) > 3 else None

    tree  = load_tree(tree_file)
    nodes = tree["nodes"]

    correct = 0
    total   = 0
    tp      = defaultdict(int)
    fp      = defaultdict(int)
    fn      = defaultdict(int)
    classes = set()

    out = open(out_file, "w", encoding="utf-8") if out_file else None

    header = "true_label,pred_label,status"
    if out:
        out.write(header + "\n")
    else:
        print(header)

    with open(data_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            try:
                features   = [float(x) for x in parts[:-1]]
                true_label = parts[-1]
                pred_label = traverse(nodes, 0, features)

                status = "OK" if pred_label == true_label else "WRONG"
                row    = f"{true_label},{pred_label},{status}"

                if out:
                    out.write(row + "\n")
                else:
                    print(row)

                classes.add(true_label)
                classes.add(pred_label)

                if pred_label == true_label:
                    correct += 1
                    tp[true_label] += 1
                else:
                    fp[pred_label] += 1
                    fn[true_label] += 1

                total += 1

            except Exception as e:
                sys.stderr.write(f"[SKIP] {e}\n")

    if out:
        out.close()
        sys.stderr.write(f"[INFO] Prediksi disimpan: {out_file}\n")

    print_report(correct, total, tp, fp, fn,
                 sorted(classes), file=sys.stderr)


if __name__ == "__main__":
    main()