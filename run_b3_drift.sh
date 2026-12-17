#!/usr/bin/env bash
set -euo pipefail
source ./config.sh
check_moa_env

TARGET_VARIANT="enriched"              # Opciones: "base", "enriched", "multiclase"
BASE_LEARNER="trees.HoeffdingTree"     # O "bayes.NaiveBayes"
CLASS_EVAL="(WindowClassificationPerformanceEvaluator -w ${WINDOW_SIZE})"

declare -A DETECTORS=(
    ["ADWIN"]="ADWINChangeDetector"
    ["DDM"]="DDM"
    ["EDDM"]="EDDM"
    ["PageHinkley"]="PageHinkleyDM"
)

echo "=== Ejecutando Tarea B3: Concept Drift (${TARGET_VARIANT}) ==="

for island in "${ISLANDS[@]}"; do
    arff_file="$(get_arff_path "$island" "$TARGET_VARIANT")"
    out_dir="${RESULTS_DIR}/b3_drift/${island}"

    for det_name in "${!DETECTORS[@]}"; do
        det_class="${DETECTORS[$det_name]}"
        echo "-> [${island}] Detector: ${det_name}..."
        run_moa "EvaluatePrequential \
            -l (drift.SingleClassifierDrift -l ${BASE_LEARNER} -d ${det_class}) \
            -s (ArffFileStream -f ${arff_file}) \
            -e ${CLASS_EVAL} \
            -f ${SAMPLE_FREQ} \
            -d ${out_dir}/${island}_${TARGET_VARIANT}_drift_${det_name}.csv" \
            > "${out_dir}/${island}_${TARGET_VARIANT}_drift_${det_name}.log" 2>&1
    done
done

echo "[OK] Tarea B3 finalizada."