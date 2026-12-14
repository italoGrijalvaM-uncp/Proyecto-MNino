# -*- coding: utf-8 -*-
import pytest

from src.chatbot import ChatbotRiesgoPapa
from src.predecir import predecir_riesgo


def _generador_falso_anclado(_prompt: str) -> str:
    return "Revisa humedad y temperatura nocturna en tu parcela de papa."


CASOS_DE_PRUEBA_20 = [
    # 1-4: Riesgo BAJO (0)
    (
        "Día normal en Huancayo",
        {
            "anomalia_tsm": 0.1,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 55.0,
            "temp_max_c": 20.0,
            "temp_min_c": 6.5,
            "humedad_relativa_pct": 68.0,
            "humedad_suelo_pct": 52.0,
            "etapa_fenologica": 1,
        },
        "ok",
        "BAJO",
    ),
    (
        "Siembra estable sin Niño",
        {
            "anomalia_tsm": 0.0,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 48.0,
            "temp_max_c": 19.5,
            "temp_min_c": 6.0,
            "humedad_relativa_pct": 65.0,
            "humedad_suelo_pct": 50.0,
            "etapa_fenologica": 1,
        },
        "ok",
        "BAJO",
    ),
    (
        "Cosecha en clima templado",
        {
            "anomalia_tsm": 0.2,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 45.0,
            "temp_max_c": 21.0,
            "temp_min_c": 5.5,
            "humedad_relativa_pct": 64.0,
            "humedad_suelo_pct": 48.0,
            "etapa_fenologica": 4,
        },
        "ok",
        "BAJO",
    ),
    (
        "Lluvia regular en Mantaro",
        {
            "anomalia_tsm": 0.3,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 60.0,
            "temp_max_c": 19.0,
            "temp_min_c": 5.0,
            "humedad_relativa_pct": 70.0,
            "humedad_suelo_pct": 55.0,
            "etapa_fenologica": 2,
        },
        "ok",
        "BAJO",
    ),
    # 5-8: Riesgo MODERADO (1)
    (
        "Veranillo leve en crecimiento",
        {
            "anomalia_tsm": 0.8,
            "fase_el_nino": 1,
            "precipitacion_acum_mm": 24.0,
            "temp_max_c": 23.0,
            "temp_min_c": 2.5,
            "humedad_relativa_pct": 48.0,
            "humedad_suelo_pct": 33.0,
            "etapa_fenologica": 2,
        },
        "ok",
        "MODERADO",
    ),
    (
        "Frío nocturno leve en tuberización",
        {
            "anomalia_tsm": 0.7,
            "fase_el_nino": 1,
            "precipitacion_acum_mm": 28.0,
            "temp_max_c": 21.5,
            "temp_min_c": 1.8,
            "humedad_relativa_pct": 52.0,
            "humedad_suelo_pct": 36.0,
            "etapa_fenologica": 3,
        },
        "ok",
        "MODERADO",
    ),
    (
        "Humedad moderada con Niño débil",
        {
            "anomalia_tsm": 0.9,
            "fase_el_nino": 1,
            "precipitacion_acum_mm": 22.0,
            "temp_max_c": 22.0,
            "temp_min_c": 2.0,
            "humedad_relativa_pct": 50.0,
            "humedad_suelo_pct": 34.0,
            "etapa_fenologica": 1,
        },
        "ok",
        "MODERADO",
    ),
    (
        "Señal oceánica moderada con suelo estable",
        {
            "anomalia_tsm": 1.1,
            "fase_el_nino": 2,
            "precipitacion_acum_mm": 38.0,
            "temp_max_c": 22.0,
            "temp_min_c": 4.2,
            "humedad_relativa_pct": 58.0,
            "humedad_suelo_pct": 44.0,
            "etapa_fenologica": 2,
        },
        "ok",
        "MODERADO",
    ),
    # 9-12: Riesgo ALTO (2)
    (
        "Helada nocturna y Niño fuerte",
        {
            "anomalia_tsm": 1.8,
            "fase_el_nino": 3,
            "precipitacion_acum_mm": 8.0,
            "temp_max_c": 22.0,
            "temp_min_c": -1.5,
            "humedad_relativa_pct": 35.0,
            "humedad_suelo_pct": 19.0,
            "etapa_fenologica": 3,
        },
        "ok",
        "ALTO",
    ),
    (
        "Helada en tuberización",
        {
            "anomalia_tsm": 1.2,
            "fase_el_nino": 2,
            "precipitacion_acum_mm": 12.0,
            "temp_max_c": 18.0,
            "temp_min_c": -1.2,
            "humedad_relativa_pct": 42.0,
            "humedad_suelo_pct": 22.0,
            "etapa_fenologica": 3,
        },
        "ok",
        "ALTO",
    ),
    (
        "Sequía severa en etapa crítica",
        {
            "anomalia_tsm": 1.6,
            "fase_el_nino": 3,
            "precipitacion_acum_mm": 5.0,
            "temp_max_c": 25.0,
            "temp_min_c": 2.0,
            "humedad_relativa_pct": 32.0,
            "humedad_suelo_pct": 16.0,
            "etapa_fenologica": 3,
        },
        "ok",
        "ALTO",
    ),
    (
        "Calor diurno con aire seco",
        {
            "anomalia_tsm": 1.4,
            "fase_el_nino": 2,
            "precipitacion_acum_mm": 10.0,
            "temp_max_c": 27.5,
            "temp_min_c": 4.0,
            "humedad_relativa_pct": 30.0,
            "humedad_suelo_pct": 24.0,
            "etapa_fenologica": 2,
        },
        "ok",
        "ALTO",
    ),
    # 13-15: Consultas incompletas o vacías
    ("", None, "incompleto", None),
    ("¿Cómo está mi cultivo hoy?", None, "incompleto", None),
    ("Tengo poca lluvia", {"temp_min_c": 2.0,
     "humedad_suelo_pct": 30.0}, "incompleto", None),
    # 16-17: Datos inválidos y ambigüedad
    (
        "Revisar valores",
        {
            "anomalia_tsm": "no_es_numero",
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 20.0,
            "temp_max_c": 20.0,
            "temp_min_c": 5.0,
            "humedad_relativa_pct": 60.0,
            "humedad_suelo_pct": 40.0,
            "etapa_fenologica": 1,
        },
        "invalido",
        None,
    ),
    (
        "???",
        {
            "anomalia_tsm": 0.2,
            "fase_el_nino": 0,
            "precipitacion_acum_mm": 40.0,
            "temp_max_c": 20.0,
            "temp_min_c": 5.0,
            "humedad_relativa_pct": 60.0,
            "humedad_suelo_pct": 40.0,
            "etapa_fenologica": 1,
        },
        "ambiguo",
        None,
    ),
    # 18-19: Derivación a especialista / SENAMHI
    ("Mi cultivo tiene tizón y necesito qué fumigar", None, "derivado", None),
    ("Quiero tramitar un seguro agrario y emergencia", None, "derivado", None),
    # 20: Prueba del cable (modelo neuronal desconectado)
    (
        "Evaluar riesgo con modelo caído",
        {
            "anomalia_tsm": 1.8,
            "fase_el_nino": 3,
            "precipitacion_acum_mm": 8.0,
            "temp_max_c": 22.0,
            "temp_min_c": -1.5,
            "humedad_relativa_pct": 35.0,
            "humedad_suelo_pct": 19.0,
            "etapa_fenologica": 3,
        },
        "degradado",
        None,
    ),
]


@pytest.mark.parametrize("mensaje,datos,estado_esperado,etiqueta_esperada", CASOS_DE_PRUEBA_20)
def test_evaluacion_20_casos_chatbot(mensaje, datos, estado_esperado, etiqueta_esperada):
    if estado_esperado == "degradado":
        def _pred_caida(d):
            return predecir_riesgo(d, ruta_modelo="modelos/no_existe.joblib")

        bot = ChatbotRiesgoPapa(
            generador_texto=_generador_falso_anclado,
            funcion_prediccion=_pred_caida,
        )
    else:
        bot = ChatbotRiesgoPapa(generador_texto=_generador_falso_anclado)

    salida = bot.responder(mensaje, datos)
    assert salida["estado"] == estado_esperado
    assert isinstance(salida["respuesta"], str) and len(
        salida["respuesta"]) > 0

    if etiqueta_esperada is not None:
        assert salida["prediccion"] is not None
        assert salida["prediccion"]["etiqueta"] == etiqueta_esperada
    if estado_esperado == "derivado":
        assert salida["derivado"] is True
    if estado_esperado == "degradado":
        assert "[Modo de respaldo activo]" in salida["respuesta"]
        assert salida["prediccion"]["probabilidades"] is None
