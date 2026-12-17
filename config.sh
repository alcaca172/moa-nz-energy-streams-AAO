#!/usr/bin/env bash
set -euo pipefail

# --- RUTAS DE MOA (Ajusta según tu instalación) ---
export MOA_DIR="./moa-release-2023.04.0/lib"
export MOA_JAR="${MOA_DIR}/moa.jar"
export SIZEOFAG_JAR="${MOA_DIR}/sizeofag-1.0.4.jar"
export JVM_MEM="-Xmx4g"

# --- RUTAS DE DATOS Y RESULTADOS ---
export DATA_DIR="./arff_datasets"
export RESULTS_DIR="./results"

# Nodos: Isla Norte (WIL0331) e Isla Sur (ISL0661)
export ISLANDS=("WIL0331" "ISL0661")

# --- PROTOCOLO DE EVALUACIÓN ---
export SAMPLE_FREQ=500       # Frecuencia de muestreo (-f 500 o 1000)
export WINDOW_SIZE=1000      # Tamaño de ventana deslizante

# --- FUNCIONES AUXILIARES ---
get_arff_path() {
    local island="$1"
    local variant="$2"
    case "$variant" in
        base)       echo "${DATA_DIR}/${island}_anom_0.5hr_th1.arff" ;;
        enriched)   echo "${DATA_DIR}/${island}_fe_0.5hr_th1.arff" ;;
        multiclase) echo "${DATA_DIR}/${island}_multiclase_0.5hr.arff" ;;
        *)
            echo "[ERROR] Variante desconocida: $variant" >&2
            exit 1
            ;;
    esac
}

check_moa_env() {
    if [[ ! -f "$MOA_JAR" ]]; then
        echo "[ERROR] No se encuentra moa.jar en: $MOA_JAR" >&2
        exit 1
    fi
    if [[ ! -f "$SIZEOFAG_JAR" ]]; then
        echo "[ERROR] No se encuentra sizeofag en: $SIZEOFAG_JAR" >&2
        exit 1
    fi
    for island in "${ISLANDS[@]}"; do
        mkdir -p "${RESULTS_DIR}"/{b1_baselines,b2_comparison,b3_drift,b4_clustering}/"${island}"
    done
}

run_moa() {
    local task_cmd="$1"
    java $JVM_MEM \
        -cp "$MOA_JAR" \
        -javaagent:"$SIZEOFAG_JAR" \
        moa.DoTask "$task_cmd"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    check_moa_env
    echo "[OK] Entorno MOA y carpetas de resultados verificados para: ${ISLANDS[*]}"
fi
