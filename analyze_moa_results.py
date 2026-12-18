#!/usr/bin/env python3
"""
Análisis y generación de tablas/gráficos para los experimentos en MOA
Tareas B1 (Baselines), B2 (Comparativa), B3 (Concept Drift) y B4 (Clustering)
Nodos: WIL0331 (Isla Norte) e ISL0661 (Isla Sur)
"""

import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURACIÓN GENERAL
# ==============================================================================
RESULTS_DIR = Path("./results")
OUTPUT_DIR = Path("./report_outputs")
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

ISLANDS = {
    "WIL0331": "Isla Norte (WIL0331)",
    "ISL0661": "Isla Sur (ISL0661)",
}

# (Opcional) Si la Persona A te pasa un CSV de fechas alineado con las filas del ARFF,
# indica aquí las rutas para mostrar fechas reales en el eje X de la Tarea B3.
# El CSV debe tener una columna llamada 'timestamp' o 'date' (o la primera columna).
DATES_FILES = {
    "WIL0331": None,  # Ejemplo: Path("./data/WIL0331_dates.csv")
    "ISL0661": None,  # Ejemplo: Path("./data/ISL0661_dates.csv")
}

# Estilo limpio para informe académico
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# UTILIDADES DE LECTURA Y FORMATO
# ==============================================================================
def find_col(df: pd.DataFrame, patterns: list[str]) -> str | None:
    """Busca la primera columna que coincida con alguno de los patrones (sin distinguir mayúsculas)."""
    for pat in patterns:
        regex = re.compile(pat, re.IGNORECASE)
        for col in df.columns:
            if regex.search(str(col)):
                return col
    return None


def read_moa_csv(path: Path) -> pd.DataFrame | None:
    """Lee un CSV estándar de EvaluatePrequential limpiando '?' y espacios."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    df = pd.read_csv(path, na_values=["?", "NaN", "nan", "-", ""])
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(axis=1, how="all")
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_clustering_csv(path: Path) -> pd.DataFrame | None:
    """
    Lee dumpClustering.csv de EvaluateClustering de forma segura,
    soportando delimitador ',' o ';', líneas vacías y archivos sin datos.
    """
    if not path.exists() or path.stat().st_size == 0:
        print(f"  [Aviso] Archivo vacío: {path.name}")
        return None

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    if len(lines) < 2:
        print(f"  [Aviso] {path.name} solo tiene {len(lines)} línea(s) (sin filas de datos):")
        for ln in lines[:3]:
            print(f"          {ln[:120]}")
        return None

    sample = "\n".join(lines[:5])
    sep = ";" if sample.count(";") > sample.count(",") else ","

    try:
        df = pd.read_csv(
            path,
            sep=sep,
            na_values=["?", "NaN", "nan", "-", ""],
            on_bad_lines="skip",
        )
    except Exception as e:
        print(f"  [Aviso] Error leyendo {path.name}: {e}")
        return None

    df.columns = [str(c).strip() for c in df.columns]
    # Eliminar solo columnas sobrantes vacías (p. ej. por coma/punto y coma final)
    df = df.dropna(axis=1, how="all")

    if df.empty or df.shape[1] == 0:
        print(f"  [Aviso] {path.name} no contiene datos numéricos válidos tras la limpieza.")
        print(f"          Cabecera: {lines[0][:120]}")
        print(f"          Fila 1:   {lines[1][:120]}")
        return None

    # Detectar si MOA guardó las métricas como filas (formato transpuesto)
    first_col_vals = df.iloc[:, 0].astype(str).str.lower().tolist()
    if any(k in " ".join(first_col_vals) for k in ["ssq", "silhouette", "purity", "f1-p"]):
        df = df.set_index(df.columns[0]).T.reset_index()
        df.rename(columns={"index": "eval_point"}, inplace=True)

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    return df

def extract_prequential_metrics(df: pd.DataFrame) -> dict:
    """Extrae los 4 indicadores clave de un CSV de EvaluatePrequential."""
    c_inst = find_col(df, [r"learning evaluation instances", r"classified instances"])
    c_acc = find_col(df, [r"classifications correct \(percent\)", r"accuracy"])
    c_kappa = find_col(df, [r"^kappa statistic \(percent\)", r"kappa statistic"])
    c_time = find_col(df, [r"evaluation time \(cpu seconds\)", r"evaluation time"])
    c_ram = find_col(df, [r"model cost \(ram-hours\)", r"ram-hours"])

    return {
        "Instancias": int(df[c_inst].dropna().iloc[-1]) if c_inst and df[c_inst].notna().any() else np.nan,
        "Accuracy (%)": df[c_acc].mean() if c_acc else np.nan,
        "Accuracy Min (%)": df[c_acc].min() if c_acc else np.nan,
        "Kappa (%)": df[c_kappa].mean() if c_kappa else np.nan,
        "Tiempo (s)": df[c_time].dropna().iloc[-1] if c_time and df[c_time].notna().any() else np.nan,
        "RAM-Hours": df[c_ram].dropna().iloc[-1] if c_ram and df[c_ram].notna().any() else np.nan,
    }


def save_table(df: pd.DataFrame, name: str):
    """Guarda una tabla en CSV y en Markdown para pegar directamente en el informe."""
    csv_path = TABLES_DIR / f"{name}.csv"
    md_path = TABLES_DIR / f"{name}.md"
    df.to_csv(csv_path, index=False, float_format="%.4f")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(df.to_markdown(index=False, floatfmt=".4f"))
    print(f"  [Tabla] {csv_path} y {md_path}")


def load_dates_map(island: str) -> pd.Series | None:
    """Carga el archivo auxiliar de fechas de la Persona A si está configurado."""
    path = DATES_FILES.get(island)
    if path is None or not Path(path).exists():
        return None
    df_d = pd.read_csv(path)
    col = find_col(df_d, [r"date", r"time", r"fecha"]) or df_d.columns[0]
    return pd.to_datetime(df_d[col], errors="coerce")


# ==============================================================================
# TAREA B1 — BASELINES Y REPRODUCCIÓN
# ==============================================================================
def analyze_b1():
    print("\n=== Procesando Tarea B1: Baselines ===")
    base_dir = RESULTS_DIR / "b1_baselines"
    rows = []
    series_data = {isl: {} for isl in ISLANDS}

    for island, island_label in ISLANDS.items():
        isl_dir = base_dir / island
        if not isl_dir.exists():
            continue
        for csv_file in sorted(isl_dir.glob(f"{island}_base_*.csv")):
            model = csv_file.stem.replace(f"{island}_base_", "")
            df = read_moa_csv(csv_file)
            if df is None:
                continue
            m = extract_prequential_metrics(df)
            rows.append({"Isla": island, "Modelo": model, **m})
            series_data[island][model] = df

    if not rows:
        print("  [Aviso] No se encontraron CSV en results/b1_baselines/")
        return

    summary = pd.DataFrame(rows).sort_values(["Isla", "Accuracy (%)"], ascending=[True, False])
    save_table(summary, "B1_baselines_resumen")

    # Gráfico: Evolución temporal de Accuracy para Baselines vs Referencia (2 paneles)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (island, island_label) in zip(axes, ISLANDS.items()):
        for model, df in series_data[island].items():
            c_inst = find_col(df, [r"learning evaluation instances"])
            c_acc = find_col(df, [r"classifications correct \(percent\)"])
            if c_inst and c_acc:
                ax.plot(df[c_inst], df[c_acc], label=model, linewidth=1.6, alpha=0.9)
        ax.set_title(f"B1 Baselines — {island_label}")
        ax.set_xlabel("Instancias evaluadas")
        ax.set_ylabel("Accuracy ventana deslizante (%)")
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "B1_baselines_evolucion.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"  [Gráfico] {out_fig}")


# ==============================================================================
# TAREA B2 — COMPARATIVA DE ALGORITMOS (BASE vs ENRICHED vs MULTICLASE)
# ==============================================================================
def analyze_b2():
    print("\n=== Procesando Tarea B2: Comparativa de Algoritmos ===")
    base_dir = RESULTS_DIR / "b2_comparison"
    rows = []

    for island in ISLANDS:
        isl_dir = base_dir / island
        if not isl_dir.exists():
            continue
        for csv_file in sorted(isl_dir.glob(f"{island}_*.csv")):
            # Formato: {island}_{variant}_{algo}.csv
            remainder = csv_file.stem.replace(f"{island}_", "", 1)
            parts = remainder.split("_", 1)
            if len(parts) != 2:
                continue
            variant, algo = parts
            df = read_moa_csv(csv_file)
            if df is None:
                continue
            m = extract_prequential_metrics(df)
            rows.append({"Isla": island, "Dataset": variant, "Algoritmo": algo, **m})

    if not rows:
        print("  [Aviso] No se encontraron CSV en results/b2_comparison/")
        return

    df_b2 = pd.DataFrame(rows).sort_values(["Isla", "Dataset", "Kappa (%)"], ascending=[True, True, False])
    save_table(df_b2, "B2_comparativa_unificada")

    # Tabla específica de ganancia: Enriched - Base (impacto del Feature Engineering)
    piv = df_b2[df_b2["Dataset"].isin(["base", "enriched"])].pivot_table(
        index=["Isla", "Algoritmo"],
        columns="Dataset",
        values=["Accuracy (%)", "Kappa (%)"]
    )
    if ("Accuracy (%)", "base") in piv.columns and ("Accuracy (%)", "enriched") in piv.columns:
        gain_df = pd.DataFrame({
            "Isla": [idx[0] for idx in piv.index],
            "Algoritmo": [idx[1] for idx in piv.index],
            "Acc Base (%)": piv[("Accuracy (%)", "base")].values,
            "Acc Enriched (%)": piv[("Accuracy (%)", "enriched")].values,
            "Delta Acc (pp)": (piv[("Accuracy (%)", "enriched")] - piv[("Accuracy (%)", "base")]).values,
            "Kappa Base (%)": piv[("Kappa (%)", "base")].values,
            "Kappa Enriched (%)": piv[("Kappa (%)", "enriched")].values,
            "Delta Kappa (pp)": (piv[("Kappa (%)", "enriched")] - piv[("Kappa (%)", "base")]).values,
        })
        save_table(gain_df, "B2_ganancia_feature_engineering")

    # --- Gráfico 1: Barras agrupadas Base vs Enriched (Accuracy y Kappa) ---
    df_be = df_b2[df_b2["Dataset"].isin(["base", "enriched"])]
    if not df_be.empty:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=False)
        metrics_cfg = [("Accuracy (%)", "Accuracy (%)"), ("Kappa (%)", "Kappa (%)")]

        for col_idx, (island, island_label) in enumerate(ISLANDS.items()):
            sub = df_be[df_be["Isla"] == island]
            algos = sorted(sub["Algoritmo"].unique())
            x = np.arange(len(algos))
            w = 0.36

            for row_idx, (metric_col, ylabel) in enumerate(metrics_cfg):
                ax = axes[row_idx, col_idx]
                vals_base = [sub[(sub["Algoritmo"] == a) & (sub["Dataset"] == "base")][metric_col].mean() for a in algos]
                vals_enr = [sub[(sub["Algoritmo"] == a) & (sub["Dataset"] == "enriched")][metric_col].mean() for a in algos]

                b1 = ax.bar(x - w / 2, vals_base, w, label="Base (anom)", color="#7f9bb8")
                b2 = ax.bar(x + w / 2, vals_enr, w, label="Enriched (fe)", color="#1f4e79")

                for bars in (b1, b2):
                    for bar in bars:
                        h = bar.get_height()
                        if not np.isnan(h):
                            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                                        ha="center", va="bottom", fontsize=7.5, xytext=(0, 2),
                                        textcoords="offset points")

                ax.set_title(f"{island_label} — {ylabel}")
                ax.set_xticks(x)
                ax.set_xticklabels(algos, rotation=22, ha="right")
                ax.set_ylabel(ylabel)
                if row_idx == 0 and col_idx == 0:
                    ax.legend(frameon=True)

        plt.tight_layout()
        out_fig = FIGURES_DIR / "B2_base_vs_enriched.png"
        plt.savefig(out_fig, bbox_inches="tight")
        plt.close()
        print(f"  [Gráfico] {out_fig}")

    # --- Gráfico 2: Multiclase (Accuracy y Kappa por algoritmo) ---
    df_mc = df_b2[df_b2["Dataset"] == "multiclase"]
    if not df_mc.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for ax, (island, island_label) in zip(axes, ISLANDS.items()):
            sub = df_mc[df_mc["Isla"] == island].sort_values("Kappa (%)", ascending=False)
            x = np.arange(len(sub))
            w = 0.36
            ax.bar(x - w / 2, sub["Accuracy (%)"], w, label="Accuracy (%)", color="#2b7bba")
            ax.bar(x + w / 2, sub["Kappa (%)"], w, label="Kappa (%)", color="#e07a5f")
            ax.set_title(f"Multiclase — {island_label}")
            ax.set_xticks(x)
            ax.set_xticklabels(sub["Algoritmo"], rotation=22, ha="right")
            ax.set_ylabel("Porcentaje (%)")
            ax.legend(frameon=True)

        plt.tight_layout()
        out_fig = FIGURES_DIR / "B2_multiclase_comparativa.png"
        plt.savefig(out_fig, bbox_inches="tight")
        plt.close()
        print(f"  [Gráfico] {out_fig}")

    # --- Gráfico 3: Trade-off Rendimiento vs Tiempo de CPU y RAM-Hours ---
    df_enr = df_b2[df_b2["Dataset"] == "enriched"]
    if df_enr.empty:
        df_enr = df_b2
    if not df_enr.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, (island, island_label) in zip(axes, ISLANDS.items()):
            sub = df_enr[df_enr["Isla"] == island].dropna(subset=["Tiempo (s)", "Kappa (%)"])
            if sub.empty:
                continue
            ram_vals = sub["RAM-Hours"].fillna(0).values
            max_ram = ram_vals.max() if ram_vals.max() > 0 else 1.0
            sizes = 80 + 500 * (ram_vals / max_ram)

            ax.scatter(sub["Tiempo (s)"], sub["Kappa (%)"], s=sizes, alpha=0.75,
                       c=range(len(sub)), cmap="tab10", edgecolors="black", linewidth=0.8)
            for _, r in sub.iterrows():
                ax.annotate(r["Algoritmo"], (r["Tiempo (s)"], r["Kappa (%)"]),
                            xytext=(6, 4), textcoords="offset points", fontsize=8.5)
            ax.set_title(f"Trade-off Eficiencia (Enriched) — {island_label}")
            ax.set_xlabel("Tiempo de evaluación CPU (segundos)")
            ax.set_ylabel("Kappa medio (%)")
            ax.text(0.02, 0.03, "Tamaño burbuja = RAM-Hours", transform=ax.transAxes,
                    fontsize=8, style="italic", color="#444444")

        plt.tight_layout()
        out_fig = FIGURES_DIR / "B2_tradeoff_tiempo_ram.png"
        plt.savefig(out_fig, bbox_inches="tight")
        plt.close()
        print(f"  [Gráfico] {out_fig}")


# ==============================================================================
# TAREA B3 — ESTUDIO DE CONCEPT DRIFT
# ==============================================================================
def extract_drift_events(df: pd.DataFrame) -> tuple[int, int, np.ndarray]:
    """
    Extrae total de cambios detectados, avisos (warnings) e índices donde saltó alarma.
    Soporta contador acumulativo (estándar MOA) o conteo por ventana.
    """
    c_inst = find_col(df, [r"learning evaluation instances"])
    c_chg = find_col(df, [r"change detected", r"change detections", r"changes detected"])
    c_warn = find_col(df, [r"warning detected", r"warning detections"])

    total_changes, total_warnings = 0, 0
    drift_points = np.array([])

    if c_chg and df[c_chg].notna().any():
        s = df[c_chg].fillna(0)
        # Si es monótona creciente -> contador acumulativo
        if s.is_monotonic_increasing and s.iloc[-1] >= s.max():
            total_changes = int(s.iloc[-1])
            deltas = s.diff().fillna(0)
            mask = deltas > 0
        else:
            total_changes = int(s.sum())
            mask = s > 0
        if c_inst:
            drift_points = df.loc[mask, c_inst].values

    if c_warn and df[c_warn].notna().any():
        sw = df[c_warn].fillna(0)
        total_warnings = int(sw.iloc[-1]) if sw.is_monotonic_increasing else int(sw.sum())

    return total_changes, total_warnings, drift_points


def analyze_b3():
    print("\n=== Procesando Tarea B3: Concept Drift ===")
    base_dir = RESULTS_DIR / "b3_drift"
    rows = []
    drift_series = {isl: {} for isl in ISLANDS}
    adwin_points = {isl: np.array([]) for isl in ISLANDS}
    all_events_rows = []

    for island in ISLANDS:
        isl_dir = base_dir / island
        if not isl_dir.exists():
            continue
        dates_s = load_dates_map(island)

        for csv_file in sorted(isl_dir.glob(f"{island}_*_drift_*.csv")):
            detector = csv_file.stem.split("_drift_")[-1]
            df = read_moa_csv(csv_file)
            if df is None:
                continue

            m = extract_prequential_metrics(df)
            n_changes, n_warnings, pts = extract_drift_events(df)

            rows.append({
                "Isla": island,
                "Detector": detector,
                "Alarmas Drift": n_changes,
                "Warnings": n_warnings,
                **m,
            })
            drift_series[island][detector] = df
            if detector.upper() == "ADWIN":
                adwin_points[island] = pts

            for pt in pts:
                idx = int(pt) - 1
                fecha = dates_s.iloc[idx] if (dates_s is not None and 0 <= idx < len(dates_s)) else None
                all_events_rows.append({
                    "Isla": island,
                    "Detector": detector,
                    "Instancia": int(pt),
                    "Fecha": fecha,
                })

    if not rows:
        print("  [Aviso] No se encontraron CSV en results/b3_drift/")
        return

    df_b3 = pd.DataFrame(rows).sort_values(["Isla", "Kappa (%)"], ascending=[True, False])
    save_table(df_b3, "B3_drift_resumen")

    if all_events_rows:
        save_table(pd.DataFrame(all_events_rows), "B3_drift_eventos_detectados")

    # Gráfico: Evolución Accuracy de los 4 detectores + líneas verticales de alarmas ADWIN
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=False)
    for ax, (island, island_label) in zip(axes, ISLANDS.items()):
        dates_s = load_dates_map(island)
        for detector, df in drift_series[island].items():
            c_inst = find_col(df, [r"learning evaluation instances"])
            c_acc = find_col(df, [r"classifications correct \(percent\)"])
            if not (c_inst and c_acc):
                continue

            x_vals = df[c_inst]
            if dates_s is not None:
                x_idx = np.clip(x_vals.astype(int) - 1, 0, len(dates_s) - 1)
                x_plot = dates_s.iloc[x_idx]
            else:
                x_plot = x_vals

            ax.plot(x_plot, df[c_acc], label=detector, linewidth=1.4, alpha=0.9)

        # Marcar alarmas de ADWIN
        pts = adwin_points[island]
        for i, pt in enumerate(pts):
            x_mark = dates_s.iloc[min(int(pt) - 1, len(dates_s) - 1)] if dates_s is not None else pt
            ax.axvline(x_mark, color="crimson", linestyle=":", alpha=0.45,
                       label="Alarma ADWIN" if i == 0 else None)

        ax.set_title(f"B3 Concept Drift (Detectores + Alarmas ADWIN) — {island_label}")
        ax.set_xlabel("Fecha" if dates_s is not None else "Instancias evaluadas")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(loc="lower left", ncol=5, frameon=True)

    plt.tight_layout()
    out_fig = FIGURES_DIR / "B3_drift_evolucion_alarmas.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close()
    print(f"  [Gráfico] {out_fig}")


# ==============================================================================
# TAREA B4 — APRENDIZAJE NO SUPERVISADO (STREAM CLUSTERING)
# ==============================================================================
def analyze_b4():
    print("\n=== Procesando Tarea B4: Stream Clustering ===")
    base_dir = RESULTS_DIR / "b4_clustering"
    rows = []
    clust_series = {isl: {} for isl in ISLANDS}

    metric_patterns = {
        "SSQ": [r"^ssq$", r"\bssq\b"],
        "Silhouette": [r"silh", r"silhouette"],
        "Purity": [r"^purity$", r"\bpurity\b"],
        "F1-P": [r"f1-p"],
        "CMM": [r"^cmm$", r"\bcmm\b"],
        "NumClusters": [r"numcluster", r"num clusters", r"macro"],
    }

    for island in ISLANDS:
        isl_dir = base_dir / island
        if not isl_dir.exists():
            continue
        for csv_file in sorted(isl_dir.glob(f"{island}_*.csv")):
            algo = csv_file.stem.split("_")[-1]
            df = read_clustering_csv(csv_file)
            if df is None or df.empty:
                continue

            entry = {"Isla": island, "Algoritmo": algo}
            for m_name, pats in metric_patterns.items():
                col = find_col(df, pats)
                entry[f"{m_name} (Media)"] = df[col].mean() if col else np.nan
                if m_name in ("SSQ", "Silhouette", "Purity") and col:
                    entry[f"{m_name} (Std)"] = df[col].std()
            rows.append(entry)
            clust_series[island][algo] = df

    if not rows:
        print("  [Aviso] No se encontraron CSV en results/b4_clustering/")
        return

    df_b4 = pd.DataFrame(rows)
    save_table(df_b4, "B4_clustering_resumen")

    # Gráfico: Evolución de SSQ, Silhouette y Purity comparando CluStream vs DenStream
    plot_metrics = [("SSQ", [r"^ssq$", r"\bssq\b"]),
                    ("Silhouette (SilhCoeff)", [r"silh", r"silhouette"]),
                    ("Purity", [r"^purity$", r"\bpurity\b"])]

    for island, island_label in ISLANDS.items():
        if not clust_series[island]:
            continue
        fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
        any_plotted = False

        for ax, (m_label, pats) in zip(axes, plot_metrics):
            for algo, df in clust_series[island].items():
                c_x = find_col(df, [r"learning evaluation instances", r"^nr$", r"eval_point"])
                x_vals = df[c_x] if c_x else np.arange(1, len(df) + 1)
                c_y = find_col(df, pats)
                if c_y and df[c_y].notna().any():
                    ax.plot(x_vals, df[c_y], label=algo, linewidth=1.6, marker="o", markersize=2.5)
                    any_plotted = True
            ax.set_ylabel(m_label)
            ax.set_title(f"{m_label} — {island_label}")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", frameon=True)

        axes[-1].set_xlabel("Ventana / Instancias evaluadas")
        if any_plotted:
            plt.tight_layout()
            out_fig = FIGURES_DIR / f"B4_clustering_{island}.png"
            plt.savefig(out_fig, bbox_inches="tight")
            print(f"  [Gráfico] {out_fig}")
        plt.close()


# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    print(f"Leyendo resultados desde: {RESULTS_DIR.resolve()}")
    analyze_b1()
    analyze_b2()
    analyze_b3()
    analyze_b4()
    print(f"\n[OK] Proceso completado. Tablas y gráficos guardados en: {OUTPUT_DIR.resolve()}")