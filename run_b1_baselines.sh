#!/usr/bin/env bash
set -euo pipefail
source ./config.sh
check_moa_env

CLASS_EVAL="(WindowClassificationPerformanceEvaluator -w ${WINDOW_SIZE})"

declare -A CLS_MODELS=(
    ["NoChange"]="functions.NoChange"
    ["MajorityClass"]="functions.MajorityClass"
    ["Ref_HoeffdingTree"]="trees.HoeffdingTree"
)

echo "=== Ejecutando Tarea B1: Baselines (Isla Norte y Sur) ==="

for island in "${ISLANDS[@]}"; do
    arff_file="$(get_arff_path "$island" "base")"
    out_dir="${RESULTS_DIR}/b1_baselines/${island}"

    for name in "${!CLS_MODELS[@]}"; do
        echo "-> [${island}] Base | ${name}..."
        run_moa "EvaluatePrequential \
            -l ${CLS_MODELS[$name]} \
            -s (ArffFileStream -f ${arff_file}) \
            -e ${CLASS_EVAL} \
            -f ${SAMPLE_FREQ} \
            -d ${out_dir}/${island}_base_${name}.csv" \
            > "${out_dir}/${island}_base_${name}.log" 2>&1
    done
done

echo "[OK] Tarea B1 finalizada."