import os
import numpy as np
import pandas as pd

DATA_DIR = "full_data"
ARFF_DIR = "arff_datasets"
NODOS = ["WIL0331", "ISL0661"]

def leer_arff_baseline(arff_path):
    """Extrae las filas de datos y la clase Anomaly exacta del ARFF baseline."""
    rows = []
    with open(arff_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith(("@", "%")):
                rows.append(line.split(","))
    cols_base = [
        "TradingPeriod", "IsProxyPriceFlag", "Year", "Month", "Day",
        "PrevAvg$PerMWHr", "PrevMed$PerMWHr", "SinPeriod", "CosPeriod",
        "SinDate", "CosDate", "Anomaly"
    ]
    df_arff = pd.DataFrame(rows, columns=cols_base)
    for c in cols_base[:-1]:
        df_arff[c] = df_arff[c].astype(float)
    df_arff["TradingPeriod"] = df_arff["TradingPeriod"].astype(int)
    return df_arff

def construir_features(df, spread_inter_isla):
    """Genera atributos causales estrictamente hacia el pasado (sin data leakage)."""
    out = df.copy()
    p_avg = out["PrevAvg$PerMWHr"]
    p_med = out["PrevMed$PerMWHr"]

    # 1. Retardos temporales (lags)
    out["Lag1_PrevAvg"] = p_avg.shift(1)
    out["Lag2_PrevAvg"] = p_avg.shift(2)
    out["Lag48_PrevAvg"] = p_avg.shift(48)

    # 2. Dinámica de cambio y asimetría intra-periodo
    out["Diff1_PrevAvg"] = p_avg - out["Lag1_PrevAvg"]
    out["Ratio_Avg_Med"] = p_avg / (p_med.abs() + 1.0)

    # 3. Ventanas deslizantes (6 periodos = 3 horas previas)
    out["RollMean_6"] = p_avg.rolling(window=6, min_periods=6).mean()
    out["RollStd_6"] = p_avg.rolling(window=6, min_periods=6).std().fillna(0.0)
    out["ZScore_6"] = (p_avg - out["RollMean_6"]) / (out["RollStd_6"] + 1.0)

    # 4. Contexto multinodo (diferencial Isla Norte - Isla Sur en t-1)
    out["Spread_Norte_Sur_Prev"] = spread_inter_isla

    # Eliminar las 48 primeras filas para evitar valores NaN
    out = out.iloc[48:].reset_index(drop=True)
    return out

def exportar_arff(df, relation_name, output_path):
    feature_cols = [c for c in df.columns if c != "Anomaly"]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"@relation {relation_name}\n\n")
        for col in feature_cols:
            f.write(f"@attribute {col} numeric\n")
        f.write("@attribute Anomaly {0,1}\n\n")
        f.write("@data\n")
        for _, row in df.iterrows():
            vals = []
            for col in feature_cols:
                if col == "TradingPeriod":
                    vals.append(str(int(row[col])))
                else:
                    vals.append(f"{row[col]:.6f}")
            vals.append(str(row["Anomaly"]))
            f.write(",".join(vals) + "\n")

# Cargar ambos nodos para calcular el spread inter-isla alineado
dfs_base = {}
for nodo in NODOS:
    arff_in = os.path.join(ARFF_DIR, f"{nodo}_anom_0.5hr_th1.arff")
    df_b = leer_arff_baseline(arff_in)

    df_csv = pd.read_csv(os.path.join(DATA_DIR, f"all_{nodo}_data.csv")).iloc[:len(df_b)]
    assert np.allclose(df_b["PrevAvg$PerMWHr"], df_csv["PrevAvg$PerMWHr"]), f"Desalineación en {nodo}"
    dfs_base[nodo] = df_b

spread = dfs_base["WIL0331"]["PrevAvg$PerMWHr"] - dfs_base["ISL0661"]["PrevAvg$PerMWHr"]

for nodo in NODOS:
    df_fe = construir_features(dfs_base[nodo], spread)
    # Reordenar columnas dejando Anomaly al final
    cols = [c for c in df_fe.columns if c != "Anomaly"] + ["Anomaly"]
    df_fe = df_fe[cols]

    out_path = os.path.join(ARFF_DIR, f"{nodo}_fe_0.5hr_th1.arff")
    exportar_arff(df_fe, f"{nodo}_fe_05hr_th1", out_path)
    anom_count = (df_fe["Anomaly"] == "1").sum()
    print(f"Generado: {out_path} | Instancias: {len(df_fe)} | Atributos: {len(cols)-1} | Anomaly=1: {anom_count} ({anom_count/len(df_fe)*100:.2f}%)")