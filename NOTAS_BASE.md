# Auditoría Base — NewZealandEnergyPrices

## 1. Formato y ubicación de los datos
* **Datos crudos completos (`full_data/`):** 7 ficheros CSV (`all_<NODO>_data.csv`) con todo el histórico por punto de conexión (PoC).
* **Datasets listos para streaming (`datasets/<NODO>/`):** Ficheros ya generados tanto en **`.arff`** (compatibles directamente con MOA) como en `.csv`. Están organizados por agregación (`avg` y `med`) y horizonte de predicción (`0.5hr`, `4hr`, `6hr`, `24hr`).
* **Datasets de anomalías (`anomaly_datasets/<NODO>/`):** Ficheros `.csv` con etiqueta binaria `Anomaly` (`0` o `1`) generados bajo distintos umbrales (`0.1`, `0.5`, `1`, `2`).

## 2. Tipo de tarea (Regresión y Clasificación/Anomalías)
El repositorio aborda **dos formulaciones complementarias**:
1. **Regresión (`end_to_end_process.ipynb` y carpeta `datasets/`):** Predicción del precio continuo de la electricidad (`$PerMWHr`, medio o mediano) a distintos horizontes temporales (30 min, 4 h, 6 h y 24 h).
2. **Clasificación binaria / Detección de anomalías (`anomaly_detection_related.ipynb` y carpeta `anomaly_datasets/`):** Detección de picos anómalos de precio (`Anomaly` $\in \{0, 1\}$).

## 3. Granularidad y nodos disponibles
* **Granularidad temporal:** Cada fila corresponde a **1 Trading Period = 30 minutos** (48 periodos por día; el horizonte `0.5hr` equivale a predecir 1 periodo por adelantado).
* **Variables incluidas:** `TradingPeriod`, `IsProxyPriceFlag`, `Year`, `Month`, `Day`, `PrevAvg$PerMWHr`, `PrevMed$PerMWHr`, codificación cíclica (`SinPeriod`, `CosPeriod`, `SinDate`, `CosDate`) y variable objetivo.
* **7 nodos (PoCs) disponibles en ambas islas:**
  * *Isla Norte:* `WGN0331` (Wellington — nodo principal en `end_to_end_process.ipynb`), `WIL0331` (Wilton), `ALB0331` (Albany), `HAM0331` (Hamilton).
  * *Isla Sur:* `ISL0661` (Islington), `SDN0331` (South Dunedin), `STK0331` (Stoke).

## 4. Baseline del repositorio (Algoritmos y métricas)
* **Librerías originales:** `CapyMOA` (interfaz Python sobre MOA) y `River`.
* **Regresión (`end_to_end_process.ipynb`):**
  * Algoritmos: `FIMTDD` (*Fast Incremental Model Tree with Drift Detection*) y `SOKNL` (*Self-Optimising K-Nearest Leaves*), tomando `WGN0331` como nodo de referencia.
  * Evaluación: `prequential_evaluation` con ventana deslizante `window_size=1000`.
  * Métricas: $R^2$, `RMSE` y `MAE`.
  * Detección de drift: `ADWIN` con `delta = 10**-6`.
* **Anomalías (`anomaly_detection_related.ipynb`):**
  * Algoritmo: `HalfSpaceTrees` (`HST-RIVER`, `window_size=256`, `height=8`, `n_trees=100`).
  * Métricas: `AUC` y `PR` (Precision-Recall).