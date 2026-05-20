#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# RunFullExperimentAB.sh
#
# Ejecuta un experimento completo ConfigA vs ConfigB:
#   Step01 Dataset index
#   Step02 Visualización de muestras
#   Step03 Validación de features
#   Step04 Chequeo de dataloaders
#   Step05 Entrenamiento
#   Step06 Evaluación test
#   Step07 Visualización de predicciones
#   Step08 Comparación A vs B
#   Step09 Reporte HTML
#
# Uso:
#   bash Scripts/RunFullExperimentAB.sh 30 4
#
# Argumentos:
#   $1 = epochs, default 30
#   $2 = batch size, default 4
# =========================================================

EPOCHS=${1:-30}
BATCH_SIZE=${2:-4}
THRESHOLD=${3:-0.5}

# Si el usuario pasa un cuarto argumento, se usa como TAG.
# Si no lo pasa, se crea uno una sola vez al inicio.
TAG=${4:-$(date +%Y%m%dT%H%M%S)}

RUN_A="Outputs/Runs/${TAG}RobustUnetConfigA"
RUN_B="Outputs/Runs/${TAG}RobustUnetConfigB"
REPORT_DIR="Outputs/Reports/${TAG}RobustUnetConfigA_vs_${TAG}RobustUnetConfigB"
COMPARISON_NAME="RobustUnet_ConfigA_vs_ConfigB"
FINAL_REPORT="${REPORT_DIR}/FinalReport_${COMPARISON_NAME}.html"

echo "========================================================="
echo "[INFO] Experimento completo ConfigA vs ConfigB"
echo "========================================================="
echo "[INFO] TAG:             ${TAG}"
echo "[INFO] RUN_A:           ${RUN_A}"
echo "[INFO] RUN_B:           ${RUN_B}"
echo "[INFO] REPORT_DIR:      ${REPORT_DIR}"
echo "[INFO] EPOCHS:          ${EPOCHS}"
echo "[INFO] BATCH_SIZE:      ${BATCH_SIZE}"
echo "[INFO] THRESHOLD:       ${THRESHOLD}"
echo "========================================================="

mkdir -p "${RUN_A}" "${RUN_B}" "${REPORT_DIR}"

# =========================================================
# STEP 00 - Auditoría inicial
# =========================================================
# Nota:
# Si Step00SetupAudit.py acepta --run, puedes activarlo aquí.
# Por ahora el flujo controlado empieza desde Step01, que crea
# ConfigUsed.yaml, AuditDataset.json y las tablas del experimento.
#
# echo "[STEP00] Auditoría ConfigA"
# python Scripts/Step00SetupAudit.py \
#   --config Configs/ConfigA.yaml \
#   --run "${RUN_A}"
#
# echo "[STEP00] Auditoría ConfigB"
# python Scripts/Step00SetupAudit.py \
#   --config Configs/ConfigB.yaml \
#   --run "${RUN_B}"

# =========================================================
# STEP 01 - Dataset index, filtros y splits
# =========================================================
echo ""
echo "========================================================="
echo "[STEP01] Dataset index ConfigA"
echo "========================================================="
python Scripts/Step01BuildDatasetIndex.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}"

echo ""
echo "========================================================="
echo "[STEP01] Dataset index ConfigB"
echo "========================================================="
python Scripts/Step01BuildDatasetIndex.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}"

# =========================================================
# STEP 02 - Visualización de muestras base
# =========================================================
echo ""
echo "========================================================="
echo "[STEP02] Visualización muestras ConfigA"
echo "========================================================="
python Scripts/Step02VisualizeSamples.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --samples 12

echo ""
echo "========================================================="
echo "[STEP02] Visualización muestras ConfigB"
echo "========================================================="
python Scripts/Step02VisualizeSamples.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --samples 12

# =========================================================
# STEP 03 - Validación de features
# =========================================================
echo ""
echo "========================================================="
echo "[STEP03] Features ConfigA"
echo "========================================================="
python Scripts/Step03BuildFeatures.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --samples 12

echo ""
echo "========================================================="
echo "[STEP03] Features ConfigB"
echo "========================================================="
python Scripts/Step03BuildFeatures.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --samples 12

# =========================================================
# STEP 04 - Chequeo DataLoaders
# =========================================================
echo ""
echo "========================================================="
echo "[STEP04] DataLoaders ConfigA"
echo "========================================================="
python Scripts/Step04CheckDataLoaders.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --feature-config ConfigA \
  --batch-size "${BATCH_SIZE}"

echo ""
echo "========================================================="
echo "[STEP04] DataLoaders ConfigB"
echo "========================================================="
python Scripts/Step04CheckDataLoaders.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --feature-config ConfigB \
  --batch-size "${BATCH_SIZE}"

# =========================================================
# STEP 05 - Entrenamiento
# =========================================================
echo ""
echo "========================================================="
echo "[STEP05] Entrenamiento ConfigA"
echo "========================================================="
python Scripts/Step05TrainUnet.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --feature-config ConfigA \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}"

echo ""
echo "========================================================="
echo "[STEP05] Entrenamiento ConfigB"
echo "========================================================="
python Scripts/Step05TrainUnet.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --feature-config ConfigB \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}"

# =========================================================
# STEP 05b - Gráficas de entrenamiento
# =========================================================
echo ""
echo "========================================================="
echo "[STEP05b] Gráficas entrenamiento ConfigA"
echo "========================================================="
python Scripts/Step05PlotTrainingCurves.py \
  --run "${RUN_A}" \
  --feature-config ConfigA

echo ""
echo "========================================================="
echo "[STEP05b] Gráficas entrenamiento ConfigB"
echo "========================================================="
python Scripts/Step05PlotTrainingCurves.py \
  --run "${RUN_B}" \
  --feature-config ConfigB

# =========================================================
# STEP 06 - Evaluación formal en test
# =========================================================
echo ""
echo "========================================================="
echo "[STEP06] Evaluación test ConfigA"
echo "========================================================="
python Scripts/Step06EvaluateUnet.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --feature-config ConfigA \
  --threshold "${THRESHOLD}"

echo ""
echo "========================================================="
echo "[STEP06] Evaluación test ConfigB"
echo "========================================================="
python Scripts/Step06EvaluateUnet.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --feature-config ConfigB \
  --threshold "${THRESHOLD}"

# =========================================================
# STEP 07 - Visualización sistemática de predicciones
# =========================================================
echo ""
echo "========================================================="
echo "[STEP07] Visualización predicciones ConfigA"
echo "========================================================="
python Scripts/Step07VisualizePredictions.py \
  --config Configs/ConfigA.yaml \
  --run "${RUN_A}" \
  --feature-config ConfigA \
  --threshold "${THRESHOLD}" \
  --max-samples 32 \
  --mode random \
  --seed 42

echo ""
echo "========================================================="
echo "[STEP07] Visualización predicciones ConfigB"
echo "========================================================="
python Scripts/Step07VisualizePredictions.py \
  --config Configs/ConfigB.yaml \
  --run "${RUN_B}" \
  --feature-config ConfigB \
  --threshold "${THRESHOLD}" \
  --max-samples 32 \
  --mode random \
  --seed 42

# =========================================================
# STEP 08 - Comparación formal
# =========================================================
echo ""
echo "========================================================="
echo "[STEP08] Comparación ConfigA vs ConfigB"
echo "========================================================="
python Scripts/Step08CompareExperiments.py \
  --run-a "${RUN_A}" \
  --run-b "${RUN_B}" \
  --output-dir "${REPORT_DIR}" \
  --name "${COMPARISON_NAME}"

# =========================================================
# STEP 09 - Reporte HTML
# =========================================================
echo ""
echo "========================================================="
echo "[STEP09] Reporte HTML"
echo "========================================================="
python Scripts/Step09BuildHtmlReport.py \
  --run-a "${RUN_A}" \
  --run-b "${RUN_B}" \
  --comparison-dir "${REPORT_DIR}" \
  --comparison-name "${COMPARISON_NAME}" \
  --output "${FINAL_REPORT}" \
  --max-prediction-pairs 8

# =========================================================
# RESUMEN FINAL
# =========================================================
echo ""
echo "========================================================="
echo "[OK] Experimento completo terminado"
echo "========================================================="
echo "[OK] RUN_A:      ${RUN_A}"
echo "[OK] RUN_B:      ${RUN_B}"
echo "[OK] REPORT_DIR: ${REPORT_DIR}"
echo "[OK] HTML:       ${FINAL_REPORT}"
echo "========================================================="

echo ""
echo "[INFO] Resumen de archivos principales:"
find "${REPORT_DIR}" -maxdepth 1 -type f | sort

echo ""
echo "[INFO] Para abrir el reporte:"
echo "  ${FINAL_REPORT}"