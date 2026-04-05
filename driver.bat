@echo off
REM driver.bat - Driver Decision Tree MapReduce (Windows Hadoop)
REM
REM Penggunaan: driver.bat [max_depth]
REM Contoh    : driver.bat 5
REM
REM Prasyarat:
REM   - Hadoop for Windows sudah terinstall & HADOOP_HOME diset
REM   - Python 3 tersedia di PATH (perintah: python)
REM   - Winutils.exe tersedia di %HADOOP_HOME%\bin\
REM
REM Struktur proyek di %USERPROFILE%\ :
REM   %USERPROFILE%\dtree_project\
REM     ├── crop_recommendation_dataset.csv
REM     ├── preprocess.py
REM     ├── init_tree.py
REM     ├── assign.py
REM     ├── mapper.py
REM     ├── reducer.py
REM     ├── build_tree.py
REM     └── predict.py

setlocal enabledelayedexpansion

REM ── Parameter ────────────────────────────────────────────────────────────────
set MAX_DEPTH=%1
if "%MAX_DEPTH%"=="" set MAX_DEPTH=5

REM ── Konfigurasi path ─────────────────────────────────────────────────────────
set LOCAL_DIR=%USERPROFILE%\dtree_project
set STREAMING_JAR=%HADOOP_HOME%\share\hadoop\tools\lib\hadoop-streaming-*.jar

set HDFS_BASE=/dtree
set HDFS_INPUT=%HDFS_BASE%/input/data_assigned.txt
set HDFS_OUT_BASE=%HDFS_BASE%/output

set CSV_FILE=%LOCAL_DIR%\crop_recommendation_dataset.csv
set DATA_CLEAN=%LOCAL_DIR%\data_clean.txt
set DATA_ASSIGNED=%LOCAL_DIR%\data_assigned.txt
set TREE_FILE=%LOCAL_DIR%\tree.json
set SPLITS_RAW=%LOCAL_DIR%\splits_raw.txt
set PREDICTIONS=%LOCAL_DIR%\predictions.txt
set TEMP_PY=%LOCAL_DIR%\check_nodes.py

REM ── Banner ───────────────────────────────────────────────────────────────────
echo ========================================
echo   Decision Tree MapReduce - Driver
echo   MAX_DEPTH = %MAX_DEPTH%
echo ========================================

REM ── Validasi file CSV ─────────────────────────────────────────────────────────
if not exist "%CSV_FILE%" (
    echo [ERROR] File tidak ditemukan: %CSV_FILE%
    echo         Letakkan crop_recommendation_dataset.csv di %LOCAL_DIR%
    exit /b 1
)

REM ── Validasi HADOOP_HOME ─────────────────────────────────────────────────────
if "%HADOOP_HOME%"=="" (
    echo [ERROR] HADOOP_HOME belum diset.
    echo         Jalankan: set HADOOP_HOME=C:\hadoop
    exit /b 1
)

REM ── [1/5] Preprocess ─────────────────────────────────────────────────────────
echo.
echo [1/5] Preprocessing dataset...
python %LOCAL_DIR%\preprocess.py %CSV_FILE% > %DATA_CLEAN%
if errorlevel 1 (
    echo [ERROR] Preprocessing gagal.
    exit /b 1
)
echo       Selesai: data_clean.txt

REM ── [2/5] Init Tree ──────────────────────────────────────────────────────────
echo.
echo [2/5] Inisialisasi tree (max_depth=%MAX_DEPTH%)...
python %LOCAL_DIR%\init_tree.py %MAX_DEPTH%
if errorlevel 1 (
    echo [ERROR] Init tree gagal.
    exit /b 1
)

REM ── [3/5] Assign awal ────────────────────────────────────────────────────────
echo.
echo [3/5] Assign awal semua data ke root node...
python %LOCAL_DIR%\assign.py %DATA_CLEAN% %TREE_FILE% > %DATA_ASSIGNED%
if errorlevel 1 (
    echo [ERROR] Assign awal gagal.
    exit /b 1
)
echo       Selesai: data_assigned.txt

REM ── [4/5] Iterasi Training ───────────────────────────────────────────────────
echo.
echo [4/5] Training Decision Tree...
echo       Setiap iterasi = satu level kedalaman pohon
echo.

REM Buat direktori HDFS
hdfs dfs -mkdir -p %HDFS_BASE%/input

REM Helper script Python untuk cek jumlah non-leaf node
(
echo import json, sys
echo with open(sys.argv[1]^) as f:
echo     t = json.load(f^)
echo n = sum(1 for nd in t['nodes'].values(^) if not nd['is_leaf']^)
echo print(n^)
) > %TEMP_PY%

set /a DEPTH=1
:TRAIN_LOOP
if %DEPTH% gtr %MAX_DEPTH% goto AFTER_TRAIN

echo -----------------------------------------
echo   Iterasi Depth %DEPTH% / %MAX_DEPTH%
echo -----------------------------------------

REM Cek node aktif
for /f %%N in ('python %TEMP_PY% %TREE_FILE%') do set NON_LEAVES=%%N
echo   Node aktif (perlu split): %NON_LEAVES%

if "%NON_LEAVES%"=="0" (
    echo   [EARLY STOP] Semua node sudah daun. Training selesai.
    goto AFTER_TRAIN
)

REM Upload data_assigned ke HDFS
hdfs dfs -rm -f %HDFS_INPUT%
hdfs dfs -put %DATA_ASSIGNED% %HDFS_INPUT%
if errorlevel 1 (
    echo [ERROR] Upload ke HDFS gagal di depth %DEPTH%
    exit /b 1
)
echo   Upload data_assigned.txt ke HDFS OK

REM Hapus output iterasi sebelumnya
hdfs dfs -rm -r -f %HDFS_OUT_BASE%/iter_%DEPTH%

REM ── MapReduce ────────────────────────────────────────────────────────────────
echo   Menjalankan MapReduce...
hadoop jar %STREAMING_JAR% ^
  -files "%LOCAL_DIR%\mapper.py,%LOCAL_DIR%\reducer.py,%TREE_FILE%" ^
  -mapper  "python mapper.py" ^
  -reducer "python reducer.py" ^
  -input   %HDFS_INPUT% ^
  -output  %HDFS_OUT_BASE%/iter_%DEPTH% ^
  -jobconf mapreduce.job.name=DecisionTree_depth_%DEPTH% ^
  -jobconf mapreduce.job.reduces=1

if errorlevel 1 (
    echo [ERROR] MapReduce gagal di depth %DEPTH%
    exit /b 1
)

REM Download hasil splits
hdfs dfs -getmerge %HDFS_OUT_BASE%/iter_%DEPTH% %SPLITS_RAW%
echo   Splits berhasil didownload: splits_raw.txt

REM Update tree dengan split terbaik
python %LOCAL_DIR%\build_tree.py %TREE_FILE% %SPLITS_RAW% %DATA_ASSIGNED%
if errorlevel 1 (
    echo [ERROR] Build tree gagal di depth %DEPTH%
    exit /b 1
)

REM Re-assign data ke node baru
python %LOCAL_DIR%\assign.py %DATA_CLEAN% %TREE_FILE% > %DATA_ASSIGNED%
echo   Data re-assigned ke node baru

set /a DEPTH=%DEPTH%+1
goto TRAIN_LOOP

:AFTER_TRAIN

REM Tampilkan info tree akhir
echo.
echo -----------------------------------------
python -c "import json; f=open(r'%TREE_FILE%'); t=json.load(f); f.close(); leaves=sum(1 for n in t['nodes'].values() if n['is_leaf']); print(f'  Total node: {len(t[chr(34)]nodes[chr(34)])}, Daun: {leaves}')"
echo -----------------------------------------

REM Bersihkan temp file
if exist %TEMP_PY% del %TEMP_PY%

REM ── [5/5] Prediksi & Evaluasi ────────────────────────────────────────────────
echo.
echo [5/5] Prediksi dan Evaluasi...
python %LOCAL_DIR%\predict.py %TREE_FILE% %DATA_CLEAN% %PREDICTIONS%
if errorlevel 1 (
    echo [ERROR] Prediksi gagal.
    exit /b 1
)

REM ── Selesai ──────────────────────────────────────────────────────────────────
echo.
echo ========================================
echo   SELESAI
echo ========================================
echo   Tree JSON   : %TREE_FILE%
echo   Prediksi    : %PREDICTIONS%
echo   Meta info   : %LOCAL_DIR%\meta.json
echo ========================================

endlocal