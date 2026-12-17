#!/usr/bin/env bash
set -euo pipefail
source ./config.sh
check_moa_env

TARGET_VARIANT="multiclase"

# Pega aquí las letras de los flags que te devuelva la GUI al marcar General, F1, SSQ y Silhouette
# Ejemplo orientativo (sustituye por los que genere tu GUI):
METRICS_FLAGS="-g -f -q -h"

echo "=== Ejecutando Tarea B4: Stream Clustering (${TARGET_VARIANT}) ==="

run_clustering_exp() {
    local island="$1"
    local algo_name="$2"
    local algo_cmd="$3"
    local arff_file="$4"
    local out_csv="$5"
    local out_log="$6"

    echo "-> [${island}] Ejecutando ${algo_name}..."
    rm -f "$out_csv"

    run_moa "EvaluateClustering \
        -l (${algo_cmd}) \
        -s (moa.streams.clustering.FileStream -f ${arff_file} -h ${SAMPLE_FREQ} -n) \
        ${METRICS_FLAGS} \
        -d ${out_csv}" \
        > "${out_log}" 2>&1
}

for island in "${ISLANDS[@]}"; do
    arff_file="$(get_arff_path "$island" "$TARGET_VARIANT")"
    out_dir="${RESULTS_DIR}/b4_clustering/${island}"

    run_clustering_exp "$island" "CluStream" "clustream.WithKmeans -k 3" \
        "$arff_file" \
        "${out_dir}/${island}_${TARGET_VARIANT}_CluStream.csv" \
        "${out_dir}/${island}_${TARGET_VARIANT}_CluStream.log"

    run_clustering_exp "$island" "DenStream" "denstream.WithDBSCAN" \
        "$arff_file" \
        "${out_dir}/${island}_${TARGET_VARIANT}_DenStream.csv" \
        "${out_dir}/${island}_${TARGET_VARIANT}_DenStream.log"
done

echo "[OK] Tarea B4 finalizada."