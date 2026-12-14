from src.predecir import predecir_riesgo


def test_prediccion_normal_riesgo_alto():
    caso_critico = {
        "anomalia_tsm": 1.8,
        "fase_el_nino": 3,
        "precipitacion_acum_mm": 8.0,
        "temp_max_c": 22.0,
        "temp_min_c": -1.5,
        "humedad_relativa_pct": 35.0,
        "humedad_suelo_pct": 19.0,
        "etapa_fenologica": 3,
    }
    resultado = predecir_riesgo(caso_critico)

    assert resultado["modo_degradado"] is False
    assert resultado["riesgo"] == 2
    assert resultado["etiqueta"] == "ALTO"
    assert isinstance(resultado["probabilidades"], dict)
    assert abs(sum(resultado["probabilidades"].values()) - 1.0) < 0.01


def test_prueba_del_cable_modo_degradado():
    caso_helada = {
        "anomalia_tsm": 1.0,
        "fase_el_nino": 2,
        "precipitacion_acum_mm": 20.0,
        "temp_max_c": 19.0,
        "temp_min_c": -1.0,
        "humedad_relativa_pct": 45.0,
        "humedad_suelo_pct": 30.0,
        "etapa_fenologica": 3,
    }
    # Forzamos una ruta inexistente para simular caída del modelo neuronal
    resultado = predecir_riesgo(
        caso_helada,
        ruta_modelo="modelos/archivo_inexistente.joblib",
    )

    assert resultado["modo_degradado"] is True
    assert resultado["riesgo"] == 2
    assert resultado["etiqueta"] == "ALTO"
    assert resultado["probabilidades"] is None
    assert "detalle_error" in resultado
