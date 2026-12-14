from pathlib import Path
import joblib
import numpy as np
import pandas as pd

FEATURES = [
    "anomalia_tsm",
    "fase_el_nino",
    "precipitacion_acum_mm",
    "temp_max_c",
    "temp_min_c",
    "humedad_relativa_pct",
    "humedad_suelo_pct",
    "etapa_fenologica",
]

ETIQUETAS_RIESGO = {
    0: "BAJO",
    1: "MODERADO",
    2: "ALTO",
}


def _respaldo_determinista(datos: dict) -> dict:
    """Modo degradado seguro ('prueba del cable') si falla la red neuronal."""
    t_min = datos.get("temp_min_c", 5.0)
    hum_suelo = datos.get("humedad_suelo_pct", 50.0)
    etapa = datos.get("etapa_fenologica", 1)

    if t_min <= 0.0 or (hum_suelo < 25.0 and etapa == 3):
        riesgo = 2
    elif t_min <= 3.5 or hum_suelo < 40.0:
        riesgo = 1
    else:
        riesgo = 0

    return {
        "riesgo": riesgo,
        "etiqueta": ETIQUETAS_RIESGO[riesgo],
        "probabilidades": None,
        "modo_degradado": True,
        "mensaje_sistema": "Motor neuronal no disponible. Usando respaldo agronómico conservador.",
    }


def predecir_riesgo(
    datos: dict,
    ruta_modelo: str = "modelos/modelo_mlp_papa.joblib",
    ruta_scaler: str = "modelos/scaler_papa.joblib",
) -> dict:
    """Recibe un diccionario con las 8 variables y devuelve el JSON de predicción."""
    try:
        if not Path(ruta_modelo).exists() or not Path(ruta_scaler).exists():
            raise FileNotFoundError("Artefactos del modelo no encontrados.")

        modelo = joblib.load(ruta_modelo)
        scaler = joblib.load(ruta_scaler)

        df_entrada = pd.DataFrame([datos])[FEATURES]
        X_scaled = scaler.transform(df_entrada.to_numpy())

        prediccion = int(modelo.predict(X_scaled)[0])
        probs = modelo.predict_proba(X_scaled)[0]

        return {
            "riesgo": prediccion,
            "etiqueta": ETIQUETAS_RIESGO[prediccion],
            "probabilidades": {
                "BAJO": round(float(probs[0]), 3),
                "MODERADO": round(float(probs[1]), 3),
                "ALTO": round(float(probs[2]), 3),
            },
            "modo_degradado": False,
            "mensaje_sistema": "Predicción generada por Red Neuronal MLP (Huancayo).",
        }

    except Exception as e:
        resultado_fallback = _respaldo_determinista(datos)
        resultado_fallback["detalle_error"] = str(e)
        return resultado_fallback


if __name__ == "__main__":
    escenarios = {
        "1. Día normal en Huancayo (Siembra)": {
            "anomalia_tsm": 0.2,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 55.0,
            "temp_max_c": 20.5,
            "temp_min_c": 6.5,
            "humedad_relativa_pct": 68.0,
            "humedad_suelo_pct": 52.0,
            "etapa_fenologica": 1,
        },
        "2. Veranillo leve / El Niño Débil (Crecimiento)": {
            "anomalia_tsm": 0.8,
            "fase_el_nino": 1,
            "precipitacion_acum_mm": 24.0,
            "temp_max_c": 23.0,
            "temp_min_c": 2.5,
            "humedad_relativa_pct": 48.0,
            "humedad_suelo_pct": 33.0,
            "etapa_fenologica": 2,
        },
        "3. Helada nocturna + El Niño Fuerte (Tuberización)": {
            "anomalia_tsm": 1.8,
            "fase_el_nino": 3,
            "precipitacion_acum_mm": 8.0,
            "temp_max_c": 22.0,
            "temp_min_c": -1.5,
            "humedad_relativa_pct": 35.0,
            "humedad_suelo_pct": 19.0,
            "etapa_fenologica": 3,
        },
    }

    for titulo, entrada in escenarios.items():
        print(f"\n=== {titulo} ===")
        print(predecir_riesgo(entrada))
