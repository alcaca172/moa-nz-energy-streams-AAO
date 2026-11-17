import os
import numpy as np
import pandas as pd

DATA_DIR = "full_data"
ARFF_DIR = "arff_datasets"
NODOS = ["WIL0331", "ISL0661"]

def cargar_datos_alineados(nodo):
    # Leemos el CSV crudos
    df_csv = pd.read_csv(os.path.join(DATA_DIR, f"all_{nodo}_data.csv"))
    
    # Recortamos al mismo tamaño que el ARFF baseline
    arff_base = os.path.join(ARFF_DIR, f"{nodo}_anom_0.5hr_th1.arff")
    with open(arff_base, "r", encoding="utf-8") as f:
        n_filas = sum(1 for l in f if l.strip() and not l.startswith(("@", "%")))
    
    return df_csv.iloc[:n_filas].copy().reset_index(drop=True)

def preparar_dataset_multiclase(df, spread_inter_isla):
    out = df.copy()
    p_avg = out["PrevAvg$PerMWHr"]
    p_med = out["PrevMed$PerMWHr"]

    # 1. Añadimos las mismas variables extra del Paso 2
    out["Lag1_PrevAvg"] = p_avg.shift(1)
    out["Lag2_PrevAvg"] = p_avg.shift(2)
    out["Lag48_PrevAvg"] = p_avg.shift(48)
    out["Diff1_PrevAvg"] = p_avg - out["Lag1_PrevAvg"]
    out["Ratio_Avg_Med"] = p_avg / (p_med.abs() + 1.0)
    out["RollMean_6"] = p_avg.rolling(window=6, min_periods=6).mean()
    out["RollStd_6"] = p_avg.rolling(window=6, min_periods=6).std().fillna(0.0)
    out["ZScore_6"] = (p_avg - out["RollMean_6"]) / (out["RollStd_6"] + 1.0)
    out["Spread_Norte_Sur_Prev"] = spread_inter_isla

    # 2. Creamos la NUEVA VARIABLE OBJETIVO mirando el precio real 30 min después (t+1)
    precio_futuro = out["Avg$PerMWHr"].shift(-1)

    # Quitamos las 48 primeras filas (sin historial) y la última (sin dato futuro)
    out = out.iloc[48:-1].reset_index(drop=True)
    precio_futuro = precio_futuro.iloc[48:-1].reset_index(drop=True)

    # Dividimos el precio futuro en 3 niveles: Normal (<85%), Alto (85%-98%), Extremo (>98%)
    corte_alto = np.percentile(precio_futuro, 85)
    corte_extremo = np.percentile(precio_futuro, 98)

    def etiquetar(precio):
        if precio > corte_extremo:
            return "Extremo"
        elif precio > corte_alto:
            return "Alto"
        return "Normal"

    out["NivelPrecio"] = precio_futuro.apply(etiquetar)

    # Borramos los precios actuales (Avg$PerMWHr y Med$PerMWHr)
    out = out.drop(columns=["Avg$PerMWHr", "Med$PerMWHr"])
    return out, corte_alto, corte_extremo

def exportar_arff_multiclase(df, relation_name, output_path):
    feature_cols = [c for c in df.columns if c != "NivelPrecio"]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"@relation {relation_name}\n\n")
        for col in feature_cols:
            f.write(f"@attribute {col} numeric\n")
        f.write("@attribute NivelPrecio {Normal,Alto,Extremo}\n\n")
        f.write("@data\n")
        for _, row in df.iterrows():
            vals = [
                str(int(row[col])) if col == "TradingPeriod" else f"{row[col]:.6f}"
                for col in feature_cols
            ]
            vals.append(str(row["NivelPrecio"]))
            f.write(",".join(vals) + "\n")

# Ejecución para ambos nodos
dfs = {nodo: cargar_datos_alineados(nodo) for nodo in NODOS}
spread = dfs["WIL0331"]["PrevAvg$PerMWHr"] - dfs["ISL0661"]["PrevAvg$PerMWHr"]

for nodo in NODOS:
    df_multi, c_alto, c_ext = preparar_dataset_multiclase(dfs[nodo], spread)
    out_path = os.path.join(ARFF_DIR, f"{nodo}_multiclase_0.5hr.arff")
    exportar_arff_multiclase(df_multi, f"{nodo}_multiclase_05hr", out_path)
    
    conteo = df_multi["NivelPrecio"].value_counts().to_dict()
    print(f"[OK] {out_path}")
    print(f"     Cortes ($/MWh): Alto > {c_alto:.2f} | Extremo > {c_ext:.2f}")
    print(f"     Distribución: {conteo}\n")