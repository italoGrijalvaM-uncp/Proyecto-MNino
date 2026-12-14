import numpy as np
import pandas as pd
from pathlib import Path

COLUMNAS_ESQUEMA = {
    "anomalia_tsm": "float64",
    "fase_el_nino": "int64",
    "precipitacion_acum_mm": "float64",
    "temp_max_c": "float64",
    "temp_min_c": "float64",
    "humedad_relativa_pct": "float64",
    "humedad_suelo_pct": "float64",
    "etapa_fenologica": "int64",
    "nivel_riesgo": "int64",
}


def clasificar_fase_el_nino(anomalia_tsm: float) -> int:
    """Clasifica la intensidad de El Niño según el índice ONI (°C)."""
    if anomalia_tsm < 0.5:
        return 0  # Neutro
    elif anomalia_tsm < 1.0:
        return 1  # Débil
    elif anomalia_tsm < 1.5:
        return 2  # Moderado
    else:
        return 3  # Fuerte


def evaluar_riesgo_agroclimatico(fila: pd.Series) -> int:
    """
    Evalúa el nivel de riesgo (0: Bajo, 1: Moderado, 2: Alto) para cultivo de papa
    en el Valle del Mantaro (Huancayo) bajo reglas agroclimáticas.
    """
    t_min = fila["temp_min_c"]
    t_max = fila["temp_max_c"]
    hum_suelo = fila["humedad_suelo_pct"]
    hum_rel = fila["humedad_relativa_pct"]
    precip = fila["precipitacion_acum_mm"]
    etapa = fila["etapa_fenologica"]
    fase_nino = fila["fase_el_nino"]
    anomalia = fila["anomalia_tsm"]

    # --- NIVEL 2: RIESGO ALTO (Heladas críticas o sequía severa en etapa clave) ---
    if t_min <= 0.0 and etapa in (2, 3):
        return 2
    if t_min <= -1.5:  # Helada severa en cualquier etapa
        return 2
    if hum_suelo < 25.0 and precip < 15.0 and (etapa == 3 or fase_nino >= 2):
        return 2
    if t_max > 26.0 and hum_rel < 40.0:
        return 2

    # --- NIVEL 1: RIESGO MODERADO (Alerta temprana o déficit inicial) ---
    if 0.0 < t_min <= 3.5:
        return 1
    if (25.0 <= hum_suelo < 40.0) or (15.0 <= precip < 35.0 and etapa in (1, 2, 3)):
        return 1
    if anomalia >= 1.0 and hum_suelo >= 40.0:
        return 1

    # --- NIVEL 0: RIESGO BAJO ---
    return 0


def generar_datos_sinteticos(n_muestras: int = 2000, semilla: int = 42) -> pd.DataFrame:
    """Genera un DataFrame sintético realista para Huancayo con el esquema definido."""
    rng = np.random.default_rng(semilla)

    # 1. Señales oceánicas (Índice ONI entre -0.5 °C y +2.5 °C)
    anomalia_tsm = np.round(rng.uniform(-0.5, 2.5, size=n_muestras), 2)
    fase_el_nino = np.array([clasificar_fase_el_nino(a) for a in anomalia_tsm])

    # 2. Condiciones locales de Huancayo (correlacionadas levemente con El Niño)
    # A mayor anomalía positiva, tiende a bajar la lluvia y aumentar la amplitud térmica
    factor_sequia = np.clip(anomalia_tsm * 8.0, 0, 20)
    precipitacion_acum_mm = np.round(
        np.clip(rng.normal(loc=45.0 - factor_sequia,
                scale=18.0, size=n_muestras), 0.0, 120.0), 1
    )

    temp_max_c = np.round(
        np.clip(rng.normal(loc=21.0 + anomalia_tsm * 1.2,
                scale=3.2, size=n_muestras), 12.0, 30.0), 1
    )
    temp_min_c = np.round(
        np.clip(rng.normal(loc=5.5 - anomalia_tsm * 1.1,
                scale=3.5, size=n_muestras), -4.0, 13.0), 1
    )

    humedad_relativa_pct = np.round(
        np.clip(rng.normal(loc=62.0 - factor_sequia * 0.7,
                scale=14.0, size=n_muestras), 20.0, 95.0), 1
    )
    humedad_suelo_pct = np.round(
        np.clip(
            0.45 * precipitacion_acum_mm + 0.35 * humedad_relativa_pct +
            rng.normal(5.0, 6.0, size=n_muestras),
            10.0,
            90.0,
        ),
        1,
    )

    # 3. Etapa fenológica de la papa (1: Siembra, 2: Crecimiento, 3: Tuberización, 4: Cosecha)
    etapa_fenologica = rng.integers(1, 5, size=n_muestras)

    df = pd.DataFrame({
        "anomalia_tsm": anomalia_tsm,
        "fase_el_nino": fase_el_nino,
        "precipitacion_acum_mm": precipitacion_acum_mm,
        "temp_max_c": temp_max_c,
        "temp_min_c": temp_min_c,
        "humedad_relativa_pct": humedad_relativa_pct,
        "humedad_suelo_pct": humedad_suelo_pct,
        "etapa_fenologica": etapa_fenologica,
    })

    # 4. Calcular nivel de riesgo base + 3% de ruido de frontera para realismo en ML
    riesgo = df.apply(evaluar_riesgo_agroclimatico, axis=1).to_numpy().copy()
    indices_ruido = rng.choice(n_muestras, size=int(
        n_muestras * 0.03), replace=False)
    for idx in indices_ruido:
        riesgo[idx] = rng.choice([0, 1, 2])

    df["nivel_riesgo"] = riesgo
    return df.astype(COLUMNAS_ESQUEMA)


if __name__ == "__main__":
    Path("datos").mkdir(exist_ok=True)
    df_huancayo = generar_datos_sinteticos(n_muestras=2500)
    ruta_csv = Path("datos/datos_huancayo.csv")
    df_huancayo.to_csv(ruta_csv, index=False)
    print(f"Dataset generado en {ruta_csv} con {len(df_huancayo)} registros.")
    print("Distribución de clases (nivel_riesgo):")
    print(df_huancayo["nivel_riesgo"].value_counts().sort_index())
