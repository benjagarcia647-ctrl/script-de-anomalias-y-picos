"""
Detector Inteligente de Picos y Anomalías de Consumo Eléctrico
Garcia Lopez Hnos — Laboratorio IA + Ingeniería en Energía Eléctrica

Qué hace:
1. Genera un perfil horario realista de 30 días (720 h) para un comercio/local
   (con picos de aire acondicionado, fines de semana y fallas inyectadas),
   o lee un CSV real si se pasa por línea de comandos:
       python3 detector_anomalias_consumo.py --csv mi_medidor.csv
2. Detecta anomalías usando dos criterios estadísticos complementarios:
   - Z-score contextual por hora del día y tipo de día (hábil vs. fin de semana)
   - Regla de Tukey (IQR) sobre la potencia activa y umbrales técnicos de cos(φ)
3. Clasifica cada evento según su probable causa eléctrica:
   - Sobrecarga / pico anormal de potencia (kW)
   - Consumo nocturno inesperado (posible fuga, equipo olvidado o falla)
   - Caída de factor de potencia (cos φ < 0.85 → riesgo de recargo)
4. Exporta:
   - anomalias_detectadas.csv (tabla lista para Excel)
   - perfil_anomalias.png (gráfico del perfil horario con eventos marcados)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generar_perfil_simulado(dias: int = 30, semilla: int = 42) -> pd.DataFrame:
    """Crea un dataset horario de ejemplo con 3 tipos de fallas eléctricas inyectadas."""
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range(start="2026-12-01 00:00", periods=dias * 24, freq="h")

    hora = fechas.hour.to_numpy()
    es_finde = np.asarray(fechas.dayofweek >= 5)

    # Curva base típica de un local/taller con aire acondicionado en verano (kW)
    base_habil = np.where(
        (hora >= 8) & (hora <= 13), 12.0 + 2.5 * np.sin((hora - 8) / 5 * np.pi),
        np.where((hora >= 17) & (hora <= 21), 13.5 + 2.0 * np.sin((hora - 17) / 4 * np.pi),
                 np.where((hora > 13) & (hora < 17), 9.0, 2.2))
    )
    base_finde = np.where((hora >= 9) & (hora <= 14), 5.5, 1.9)
    kw = np.where(es_finde, base_finde, base_habil) + rng.normal(0, 0.55, len(fechas))
    kw = np.clip(kw, 0.8, None)

    # Factor de potencia base (normalmente entre 0.89 y 0.96)
    cos_phi = np.clip(0.93 + rng.normal(0, 0.018, len(fechas)), 0.86, 0.99)

    # --- Inyección de anomalías reales para probar el detector ---
    # 1) Consumo nocturno anómalo (equipo o bomba encendida de madrugada)
    idx_noct = (fechas >= "2026-12-06 01:00") & (fechas <= "2026-12-06 04:00")
    kw[idx_noct] += 7.8

    # 2) Pico de sobrecarga en horario comercial
    idx_pico1 = fechas == "2026-12-11 19:00"
    idx_pico2 = fechas == "2026-12-18 11:00"
    kw[idx_pico1] += 11.5
    kw[idx_pico2] += 10.2

    # 3) Caída brusca del factor de potencia (ej. salida de banco de capacitores)
    idx_fp = (fechas >= "2026-12-22 10:00") & (fechas <= "2026-12-22 13:00")
    cos_phi[idx_fp] = rng.uniform(0.66, 0.74, idx_fp.sum())

    # Corriente trifásica aproximada (380 V)
    corriente_a = (kw * 1000.0) / (np.sqrt(3) * 380.0 * cos_phi)

    return pd.DataFrame({
        "timestamp": fechas,
        "potencia_kw": np.round(kw, 2),
        "cos_phi": np.round(cos_phi, 3),
        "corriente_a": np.round(corriente_a, 2),
    })


def detectar_anomalias(df: pd.DataFrame, z_umbral: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalúa cada registro horario contra su patrón esperado (hora + tipo de día)."""
    datos = df.copy()
    datos["timestamp"] = pd.to_datetime(datos["timestamp"])
    datos["hora"] = datos["timestamp"].dt.hour
    datos["es_finde"] = (datos["timestamp"].dt.dayofweek >= 5).astype(int)

    # Estadísticas robustas por grupo (hora + hábil/finde)
    stats = (
        datos.groupby(["hora", "es_finde"])["potencia_kw"]
        .agg(
            mediana_kw="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
            mad=lambda s: np.median(np.abs(s - np.median(s))),
        )
        .reset_index()
    )
    datos = datos.merge(stats, on=["hora", "es_finde"], how="left")

    # Z-score robusto (usa MAD en lugar de desvío estándar para no sesgar con picos)
    sigma_rob = np.where(datos["mad"] > 0.1, 1.4826 * datos["mad"], 0.6)
    datos["z_robusto"] = (datos["potencia_kw"] - datos["mediana_kw"]) / sigma_rob
    iqr = np.maximum(datos["q3"] - datos["q1"], 0.8)
    datos["lim_sup_iqr"] = datos["q3"] + 2.2 * iqr

    # Reglas técnicas y estadísticas
    es_pico_kw = (datos["z_robusto"] > z_umbral) & (datos["potencia_kw"] > datos["lim_sup_iqr"])
    es_nocturno = es_pico_kw & ((datos["hora"] <= 5) | (datos["hora"] >= 23))
    es_bajo_fp = datos["cos_phi"] < 0.85

    datos["tipo_anomalia"] = ""
    datos["severidad"] = ""
    datos["diagnostico"] = ""

    for idx, row in datos.iterrows():
        if es_nocturno.iloc[idx]:
            datos.at[idx, "tipo_anomalia"] = "Consumo nocturno anómalo"
            datos.at[idx, "severidad"] = "ALTA" if row["z_robusto"] > 5 else "MEDIA"
            datos.at[idx, "diagnostico"] = "Posible equipo olvidado, bomba trabada o fuga de corriente."
        elif es_pico_kw.iloc[idx]:
            datos.at[idx, "tipo_anomalia"] = "Pico de sobrecarga (kW)"
            datos.at[idx, "severidad"] = "ALTA" if row["z_robusto"] > 6 else "MEDIA"
            datos.at[idx, "diagnostico"] = "Demanda muy superior al patrón horario. Revisar simultaneidad y térmica."
        elif es_bajo_fp.iloc[idx]:
            datos.at[idx, "tipo_anomalia"] = "Bajo factor de potencia"
            datos.at[idx, "severidad"] = "ALTA" if row["cos_phi"] < 0.75 else "MEDIA"
            datos.at[idx, "diagnostico"] = "Riesgo de recargo por reactiva. Verificar banco de capacitores."

    anomalias = datos[datos["tipo_anomalia"] != ""].copy().sort_values("timestamp")
    return datos, anomalias


def imprimir_resumen(datos: pd.DataFrame, anomalias: pd.DataFrame) -> None:
    energia_kwh = datos["potencia_kw"].sum()
    p_media = datos["potencia_kw"].mean()
    p_max = datos["potencia_kw"].max()
    factor_carga = p_media / p_max if p_max > 0 else 0.0
    fp_prom = datos["cos_phi"].mean()

    print("=" * 68)
    print("  REPORTE DE ANÁLISIS ENERGÉTICO Y ANOMALÍAS — GARCIA LOPEZ HNOS")
    print("=" * 68)
    print(f"Período analizado : {datos['timestamp'].min():%d/%m/%Y} al {datos['timestamp'].max():%d/%m/%Y} ({len(datos)} h)")
    print(f"Energía total     : {energia_kwh:,.1f} kWh")
    print(f"Potencia media    : {p_media:.2f} kW")
    print(f"Demanda máxima    : {p_max:.2f} kW (Factor de carga: {factor_carga:.2f})")
    print(f"cos(φ) promedio   : {fp_prom:.3f}")
    print(f"Anomalías totales : {len(anomalias)}")
    print("-" * 68)

    if anomalias.empty:
        print("No se detectaron anomalías fuera de los parámetros normales.")
    else:
        for _, r in anomalias.iterrows():
            print(
                f"[{r['severidad']:5s}] {r['timestamp']:%d/%m %H:%M} | "
                f"{r['potencia_kw']:5.2f} kW (esp. {r['mediana_kw']:4.1f}) | "
                f"cosφ={r['cos_phi']:.2f} | {r['tipo_anomalia']}"
            )
            print(f"        → {r['diagnostico']}")
    print("=" * 68)


def graficar_perfil(datos: pd.DataFrame, anomalias: pd.DataFrame, salida_png: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor("#ffffff")

    ax1.plot(datos["timestamp"], datos["potencia_kw"], color="#0284c7", linewidth=1.1, label="Potencia activa (kW)")
    ax1.plot(datos["timestamp"], datos["mediana_kw"], color="#64748b", linewidth=0.9, linestyle="--", alpha=0.75, label="Patrón esperado (mediana horaria)")

    if not anomalias.empty:
        kw_anom = anomalias[anomalias["tipo_anomalia"].str.contains("nocturno|sobrecarga", case=False)]
        if not kw_anom.empty:
            ax1.scatter(kw_anom["timestamp"], kw_anom["potencia_kw"], color="#dc2626", s=46, zorder=5, label="Anomalía kW detectada")

    ax1.set_title("Perfil Horario de Consumo y Detección de Anomalías", fontsize=13, fontweight="bold", pad=10)
    ax1.set_ylabel("Potencia (kW)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    ax2.plot(datos["timestamp"], datos["cos_phi"], color="#059669", linewidth=1.1, label="Factor de potencia cos(φ)")
    ax2.axhline(0.85, color="#d97706", linestyle="--", linewidth=1.0, label="Límite ref. 0.85")
    if not anomalias.empty:
        fp_anom = anomalias[anomalias["tipo_anomalia"].str.contains("factor de potencia", case=False)]
        if not fp_anom.empty:
            ax2.scatter(fp_anom["timestamp"], fp_anom["cos_phi"], color="#dc2626", s=42, zorder=5, label="Caída cos(φ)")

    ax2.set_ylabel("cos(φ)")
    ax2.set_xlabel("Fecha")
    ax2.set_ylim(0.55, 1.02)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=9)

    fig.tight_layout()
    fig.savefig(salida_png, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detector de picos y anomalías de consumo eléctrico.")
    parser.add_argument("--csv", type=str, default=None, help="Ruta a CSV con columnas: timestamp, potencia_kw, cos_phi")
    parser.add_argument("--z", type=float, default=3.0, help="Umbral Z-score robusto (por defecto 3.0)")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent

    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        df = generar_perfil_simulado()

    datos, anomalias = detectar_anomalias(df, z_umbral=args.z)
    imprimir_resumen(datos, anomalias)

    csv_out = out_dir / "anomalias_detectadas.csv"
    png_out = out_dir / "perfil_anomalias.png"

    cols = ["timestamp", "potencia_kw", "mediana_kw", "cos_phi", "corriente_a", "z_robusto", "severidad", "tipo_anomalia", "diagnostico"]
    anomalias[cols].to_csv(csv_out, index=False, encoding="utf-8-sig")
    graficar_perfil(datos, anomalias, png_out)

    print(f"\nArchivos generados en {out_dir}:")
    print(f" - {csv_out.name}")
    print(f" - {png_out.name}")


if __name__ == "__main__":
    main()