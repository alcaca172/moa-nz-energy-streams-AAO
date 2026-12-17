#!/usr/bin/env bash
set -euo pipefail
source ./config.sh
check_moa_env

CLASS_EVAL="(WindowClassificationPerformanceEvaluator -w ${WINDOW_SIZE})"
VARIANTS=("base" "enriched" "multiclase")

declare -A CLS_ALGOS=(
    ["NaiveBayes"]="bayes.NaiveBayes"
    ["HoeffdingTree"]="trees.HoeffdingTree"
    ["HoeffdingAdaptiveTree"]="trees.HoeffdingAdaptiveTree"
    ["LeveragingBagging"]="meta.LeveragingBag"
    ["OzaBagAdwin"]="meta.OzaBagAdwin"
)

echo "=== Ejecutando Tarea B2: Comparativa Base vs Enriched vs Multiclase ==="

for island in "${ISLANDS[@]}"; do
    out_dir="${RESULTS_DIR}/b2_comparison/${island}"

    for variant in "${VARIANTS[@]}"; do
        arff_file="$(get_arff_path "$island" "$variant")"

        for algo_name in "${!CLS_ALGOS[@]}"; do
            echo "-> [${island}] ${variant} | ${algo_name}..."
            run_moa "EvaluatePrequential \
                -l ${CLS_ALGOS[$algo_name]} \
                -s (ArffFileStream -f ${arff_file}) \
                -e ${CLASS_EVAL} \
                -f ${SAMPLE_FREQ} \
                -d ${out_dir}/${island}_${variant}_${algo_name}.csv" \
                > "${out_dir}/${island}_${variant}_${algo_name}.log" 2>&1
        done
    done
done

echo "[OK] Tarea B2 finalizada."