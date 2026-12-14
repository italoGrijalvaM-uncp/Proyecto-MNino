import pandas as pd
from src.datos import (
    COLUMNAS_ESQUEMA,
    generar_datos_sinteticos,
    evaluar_riesgo_agroclimatico,
)


def test_esquema_y_tipos():
    df = generar_datos_sinteticos(n_muestras=100, semilla=123)
    assert list(df.columns) == list(COLUMNAS_ESQUEMA.keys())
    for col, tipo in COLUMNAS_ESQUEMA.items():
        assert str(df[col].dtype) == tipo


def test_rangos_fisicos_validos():
    df = generar_datos_sinteticos(n_muestras=200, semilla=123)
    assert not df.isnull().any().any()
    assert df["precipitacion_acum_mm"].min() >= 0.0
    assert df["humedad_suelo_pct"].between(0.0, 100.0).all()
    assert df["etapa_fenologica"].isin([1, 2, 3, 4]).all()
    assert df["nivel_riesgo"].isin([0, 1, 2]).all()


def test_regla_riesgo_alto_helada_tuberizacion():
    caso_helada = pd.Series({
        "anomalia_tsm": 1.2,
        "fase_el_nino": 2,
        "precipitacion_acum_mm": 20.0,
        "temp_max_c": 18.0,
        "temp_min_c": -1.0,  # Helada crítica
        "humedad_relativa_pct": 50.0,
        "humedad_suelo_pct": 35.0,
        "etapa_fenologica": 3,  # Tuberización
    })
    assert evaluar_riesgo_agroclimatico(caso_helada) == 2
