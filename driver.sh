MAX_DEPTH=${1:-5}

# ── Konfigurasi ────────────────────────────────────────────────────────────────
LOCAL_DIR=~/dtree_project
STREAMING_JAR=$HADOOP_HOME/share/hadoop/tools/lib/hadoop-streaming*.jar

HDFS_BASE=/dtree
HDFS_INPUT=$HDFS_BASE/input/data_assigned.txt
HDFS_OUT_BASE=$HDFS_BASE/output

CSV_FILE=$LOCAL_DIR/crop_recommendation_dataset.csv
DATA_CLEAN=$LOCAL_DIR/data_clean.txt
DATA_ASSIGNED=$LOCAL_DIR/data_assigned.txt
TREE_FILE=$LOCAL_DIR/tree.json
SPLITS_RAW=$LOCAL_DIR/splits_raw.txt
PREDICTIONS=$LOCAL_DIR/predictions.txt

# ── Validasi ───────────────────────────────────────────────────────────────────
echo "========================================"
echo "  Decision Tree MapReduce - Driver"
echo "  MAX_DEPTH = $MAX_DEPTH"
echo "========================================"

if [ ! -f "$CSV_FILE" ]; then
  echo "[ERROR] File tidak ditemukan: $CSV_FILE"
  echo "        Letakkan crop_recommendation_dataset.csv di $LOCAL_DIR"
  exit 1
fi

if [ -z "$HADOOP_HOME" ]; then
  echo "[ERROR] HADOOP_HOME belum diset. Jalankan: export HADOOP_HOME=<path>"
  exit 1
fi

# ── [1/5] Preprocess ──────────────────────────────────────────────────────────
echo ""
echo "[1/5] Preprocessing dataset..."
python3 $LOCAL_DIR/preprocess.py $CSV_FILE > $DATA_CLEAN
N_RECORDS=$(wc -l < $DATA_CLEAN)
echo "      Selesai: $N_RECORDS records → $DATA_CLEAN"

# ── [2/5] Init Tree ───────────────────────────────────────────────────────────
echo ""
echo "[2/5] Inisialisasi tree (max_depth=$MAX_DEPTH)..."
python3 $LOCAL_DIR/init_tree.py $MAX_DEPTH

# ── [3/5] Assign awal (semua ke root node 0) ──────────────────────────────────
echo ""
echo "[3/5] Assign awal semua data ke root node..."
python3 $LOCAL_DIR/assign.py $DATA_CLEAN $TREE_FILE > $DATA_ASSIGNED
echo "      Selesai: $(wc -l < $DATA_ASSIGNED) baris di data_assigned.txt"

# ── [4/5] Iterasi Training per Depth ─────────────────────────────────────────
echo ""
echo "[4/5] Training Decision Tree..."
echo "      Setiap iterasi = satu level kedalaman pohon"
echo ""

# Upload data awal ke HDFS
hdfs dfs -mkdir -p $HDFS_BASE/input

for ((depth=1; depth<=MAX_DEPTH; depth++))
do
  echo "─────────────────────────────────────────"
  echo "  Iterasi Depth $depth / $MAX_DEPTH"
  echo "─────────────────────────────────────────"

  # Cek apakah masih ada node yang perlu displit
  NON_LEAVES=$(python3 -c "
import json
with open('$TREE_FILE') as f:
    t = json.load(f)
print(sum(1 for n in t['nodes'].values() if not n['is_leaf']))
")
  echo "  Node aktif (perlu split): $NON_LEAVES"

  if [ "$NON_LEAVES" -eq "0" ]; then
    echo "  [EARLY STOP] Semua node sudah daun. Training selesai."
    break
  fi

  # Upload data_assigned ke HDFS
  hdfs dfs -rm -f $HDFS_INPUT
  hdfs dfs -put $DATA_ASSIGNED $HDFS_INPUT
  echo "  Upload data_assigned.txt → HDFS OK"

  # Hapus output iterasi sebelumnya
  hdfs dfs -rm -r -f $HDFS_OUT_BASE/iter_$depth

  # ── MapReduce: Cari split terbaik per (node, fitur) ──────────────────────
  echo "  Menjalankan MapReduce..."
  hadoop jar $STREAMING_JAR \
    -files $LOCAL_DIR/mapper.py,$LOCAL_DIR/reducer.py,$TREE_FILE \
    -mapper  "python3 mapper.py" \
    -reducer "python3 reducer.py" \
    -input   $HDFS_INPUT \
    -output  $HDFS_OUT_BASE/iter_$depth \
    -jobconf mapreduce.job.name="DecisionTree_depth_$depth" \
    -jobconf mapreduce.job.reduces=1

  if [ $? -ne 0 ]; then
    echo "  [ERROR] MapReduce gagal di depth $depth"
    exit 1
  fi

  # ── Download hasil splits ─────────────────────────────────────────────────
  hdfs dfs -getmerge $HDFS_OUT_BASE/iter_$depth $SPLITS_RAW
  N_SPLITS=$(wc -l < $SPLITS_RAW)
  echo "  Kandidat splits ditemukan: $N_SPLITS"

  # ── Update tree dengan split terbaik ─────────────────────────────────────
  python3 $LOCAL_DIR/build_tree.py $TREE_FILE $SPLITS_RAW $DATA_ASSIGNED

  # ── Re-assign data ke node baru ───────────────────────────────────────────
  python3 $LOCAL_DIR/assign.py $DATA_CLEAN $TREE_FILE > $DATA_ASSIGNED
  echo "  Data re-assigned ke node baru"
done

echo ""
echo "─────────────────────────────────────────"
TOTAL_NODES=$(python3 -c "
import json
with open('$TREE_FILE') as f:
    t = json.load(f)
leaves = sum(1 for n in t['nodes'].values() if n['is_leaf'])
print(f'Total node: {len(t[\"nodes\"])}, Daun: {leaves}')
")
echo "  $TOTAL_NODES"
echo "─────────────────────────────────────────"

# ── [5/5] Prediksi & Evaluasi ─────────────────────────────────────────────────
echo ""
echo "[5/5] Prediksi & Evaluasi..."
python3 $LOCAL_DIR/predict.py $TREE_FILE $DATA_CLEAN $PREDICTIONS

echo ""
echo "========================================"
echo "  SELESAI"
echo "========================================"
echo "  Tree JSON   : $TREE_FILE"
echo "  Prediksi    : $PREDICTIONS"
echo "  Meta info   : $LOCAL_DIR/meta.json"
echo "========================================"