import glob
import os
import pandas as pd

os.makedirs("arff_datasets", exist_ok=True)

# 1. Auditar los 7 ficheros de /full_data
print("=== AUDITORÍA DE full_data/ ===")
for ruta in sorted(glob.glob("full_data/*.csv")):
    df_tmp = pd.read_csv(ruta)
    print(f"{os.path.basename(ruta):22s} | Filas: {len(df_tmp):6d} | Columnas: {list(df_tmp.columns)}")

# 2. Conversión CSV -> ARFF para clasificación en MOA
def convertir_anomalia_a_arff(ruta_csv, ruta_salida_arff, relacion):
    df = pd.read_csv(ruta_csv).dropna().reset_index(drop=True)
    df["Anomaly"] = df["Anomaly"].astype(int)

    cols_features = [c for c in df.columns if c != "Anomaly"]
    df = df[cols_features + ["Anomaly"]]

    with open(ruta_salida_arff, "w", encoding="utf-8") as f:
        f.write(f"@relation {relacion}\n\n")
        for col in cols_features:
            f.write(f"@attribute {col} numeric\n")
        f.write("@attribute Anomaly {0,1}\n\n")
        f.write("@data\n")
        for row in df.itertuples(index=False):
            f.write(",".join(str(v) for v in row) + "\n")

    n_anom = df["Anomaly"].sum()
    pct = (n_anom / len(df)) * 100
    print(f"[OK] {os.path.basename(ruta_salida_arff):30s} | Filas: {len(df):6d} | Anomalías: {n_anom:4d} ({pct:.2f}%)")

# 3. Convertir los 6 nodos disponibles para el escenario estándar (avg, 0.5hr, umbral 1)
print("\n=== CONVERSIÓN DE ANOMALÍAS A ARFF (avg_0.5hr_1) ===")
nodos_anomalia = ["WIL0331", "ALB0331", "HAM0331", "ISL0661", "SDN0331", "STK0331"]

for nodo in nodos_anomalia:
    ruta_in = f"anomaly_datasets/{nodo}/{nodo}_avg_0.5hr_1.csv"
    ruta_out = f"arff_datasets/{nodo}_anom_0.5hr_th1.arff"
    convertir_anomalia_a_arff(ruta_in, ruta_out, f"{nodo.lower()}_anomaly_05hr")