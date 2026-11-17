import glob
import os
import pandas as pd

# 1. Inspeccionar los CSV originales (ajusta la ruta si es necesario)
csv_files = glob.glob("full_data/*.csv", recursive=True)
print("CSVs encontrados:", csv_files)

if csv_files:
    df_sample = pd.read_csv(csv_files[0])
    print("\n--- Columnas en el CSV crudo ---")
    print(df_sample.dtypes)
    print("\nPrimeras 3 filas:")
    print(df_sample.head(3))

# 2. Auditar tamaño y desbalanceo en los ARFF generados (WIL0331 e ISL0661)
print("\n--- Resumen de los ARFF baseline ---")
for arff_path in sorted(glob.glob("arff_datasets/*.arff")):
    with open(arff_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith(("@", "%"))]
    clases = [l.split(",")[-1] for l in lines]
    total = len(clases)
    anom = clases.count("1")
    pct = (anom / total * 100) if total > 0 else 0
    print(f"{os.path.basename(arff_path)}: {total} instancias | Anomaly=1: {anom} ({pct:.2f}%)")