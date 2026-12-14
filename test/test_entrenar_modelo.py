import json
import numpy as np
import pytest

from src.datos import generar_datos_sinteticos
from src.entrenar_modelo import (
    FEATURES,
    evaluar_conjunto,
    f2_score_clase_critica,
    main,
)


def test_f2_score_rango_y_casos_extremos():
    y_true = np.array([0, 2, 2, 1, 2])
    y_pred_perfecto = np.array([0, 2, 2, 1, 2])
    y_pred_nulo = np.array([0, 0, 0, 1, 0])

    f2_perf = f2_score_clase_critica(y_true, y_pred_perfecto)
    f2_nulo = f2_score_clase_critica(y_true, y_pred_nulo)

    assert pytest.approx(f2_perf, rel=1e-5) == 1.0
    assert f2_nulo == 0.0


def test_evaluar_conjunto_claves_y_rangos():
    y_true = np.array([0, 1, 2, 2, 1, 0])
    y_pred = np.array([0, 1, 2, 1, 1, 0])

    res = evaluar_conjunto("Prueba", y_true, y_pred)
    claves_esperadas = {
        "modelo",
        "recall_riesgo_alto",
        "precision_riesgo_alto",
        "f1_riesgo_alto",
        "f2_riesgo_alto",
        "f1_macro",
    }
    assert claves_esperadas.issubset(res.keys())
    for k in claves_esperadas - {"modelo"}:
        assert 0.0 <= res[k] <= 1.0


def test_pipeline_entrenamiento_genera_artefactos(tmp_path, monkeypatch):
    # Crear un dataset pequeño temporal para que la prueba corra rápido
    df_mini = generar_datos_sinteticos(n_muestras=120, semilla=7)
    csv_temp = tmp_path / "datos_mini.csv"
    df_mini.to_csv(csv_temp, index=False)

    # Cambiar directorio de trabajo a tmp_path para no ensuciar modelos/ o docs/ reales
    monkeypatch.chdir(tmp_path)

    main(ruta_csv=str(csv_temp), semilla=7)

    assert (tmp_path / "modelos" / "modelo_mlp_papa.joblib").exists()
    assert (tmp_path / "modelos" / "scaler_papa.joblib").exists()
    ficha_path = tmp_path / "modelos" / "ficha_modelo_papa.json"
    assert ficha_path.exists()

    with open(ficha_path, encoding="utf-8") as f:
        ficha = json.load(f)

    assert ficha["cultivo"] == "Papa (Solanum tuberosum)"
    assert ficha["particion"]["train"] == 0.70
    assert len(ficha["graficas_generadas"]) == 3
    for ruta_grafica in ficha["graficas_generadas"]:
        assert (tmp_path / ruta_grafica).exists()
    assert all(col in df_mini.columns for col in FEATURES)
