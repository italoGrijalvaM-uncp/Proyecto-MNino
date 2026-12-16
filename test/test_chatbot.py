import pytest

from src.chatbot import (
    SALUDO_INICIAL_BOT,
    ChatbotWhatsAppPapa,
)
from src.predecir import FEATURES, predecir_riesgo


DATOS_COMPLETOS_BAJO = {
    "anomalia_tsm": 0.1,
    "fase_el_nino": 0,
    "precipitacion_acum_mm": 55.0,
    "temp_max_c": 20.0,
    "temp_min_c": 6.5,
    "humedad_relativa_pct": 68.0,
    "humedad_suelo_pct": 52.0,
    "etapa_fenologica": 1,
}

DATOS_COMPLETOS_MODERADO = {
    "anomalia_tsm": 0.8,
    "fase_el_nino": 1,
    "precipitacion_acum_mm": 24.0,
    "temp_max_c": 23.0,
    "temp_min_c": 2.5,
    "humedad_relativa_pct": 48.0,
    "humedad_suelo_pct": 33.0,
    "etapa_fenologica": 2,
}

DATOS_COMPLETOS_ALTO = {
    "anomalia_tsm": 1.8,
    "fase_el_nino": 3,
    "precipitacion_acum_mm": 8.0,
    "temp_max_c": 22.0,
    "temp_min_c": -1.5,
    "humedad_relativa_pct": 35.0,
    "humedad_suelo_pct": 19.0,
    "etapa_fenologica": 3,
}


CASOS_PARAMETRIZADOS = [
    # Predicciones con ficha completa
    ("Día normal en Huancayo", DATOS_COMPLETOS_BAJO, "ok", "BAJO"),
    ("Veranillo leve en crecimiento", DATOS_COMPLETOS_MODERADO, "ok", "MODERADO"),
    ("Helada nocturna y Niño fuerte", DATOS_COMPLETOS_ALTO, "ok", "ALTO"),
    # Consultas vacías o sin datos
    ("", None, "incompleto", None),
    ("¿Cómo está mi cultivo hoy?", None, "incompleto", None),
    # Derivación fuera de alcance (hongos, plagas, trámites)
    ("hola, mis plantas tienen hongos", None, "derivado", None),
    ("Mi cultivo tiene tizón y necesito qué fumigar", None, "derivado", None),
    ("Quiero tramitar un seguro agrario", None, "derivado", None),
    # Datos inválidos
    (
        "Revisar valores",
        {**DATOS_COMPLETOS_BAJO, "anomalia_tsm": "no_es_numero"},
        "invalido",
        None,
    ),
]


def test_saludo_inicial_y_reinicio():
    bot = ChatbotWhatsAppPapa()
    assert bot.historial[0]["role"] == "assistant"
    assert bot.historial[0]["content"] == SALUDO_INICIAL_BOT

    bot.responder("hola, mis plantas tienen hongos")
    assert len(bot.historial) >= 3

    bot.reiniciar_conversacion()
    assert bot.historial == [
        {"role": "assistant", "content": SALUDO_INICIAL_BOT}]
    assert bot.datos_acumulados == {}
    assert bot.esperando_confirmacion_parcial is False


@pytest.mark.parametrize("mensaje,datos,estado_esperado,etiqueta_esperada", CASOS_PARAMETRIZADOS)
def test_casos_conversacionales_chatbot(mensaje, datos, estado_esperado, etiqueta_esperada):
    bot = ChatbotWhatsAppPapa()
    salida = bot.responder(mensaje, nuevos_datos=datos)

    assert salida["estado"] == estado_esperado
    assert isinstance(salida["respuesta"], str) and len(
        salida["respuesta"].strip()) > 0

    if etiqueta_esperada is not None:
        assert salida["prediccion"] is not None
        assert salida["prediccion"]["etiqueta"] == etiqueta_esperada

    if estado_esperado == "derivado":
        assert salida["derivado"] is True


def test_pregunta_por_faltantes_y_prediccion_con_confirmacion():
    bot = ChatbotWhatsAppPapa()

    # Turno 1: envía solo algunos parámetros
    r1 = bot.responder(
        "En tuberización hubo -1.5 grados y poca lluvia",
        nuevos_datos={"temp_min_c": -1.5,
                      "precipitacion_acum_mm": 8.0, "etapa_fenologica": 3},
    )
    assert r1["estado"] == "incompleto"
    assert bot.esperando_confirmacion_parcial is True
    assert "faltantes" in r1
    assert set(r1["faltantes"]) == set(FEATURES) - {
        "temp_min_c",
        "precipitacion_acum_mm",
        "etapa_fenologica",
    }
    assert "predicción con los datos faltantes" in r1["respuesta"]

    # Turno 2: el usuario pide predecir con los datos faltantes / por defecto
    r2 = bot.responder("hazlo con los datos que tienes")
    assert r2["estado"] == "ok"
    assert r2["prediccion"] is not None
    assert r2["prediccion"]["etiqueta"] in {"BAJO", "MODERADO", "ALTO"}
    assert "completé por defecto" in r2["respuesta"]
    assert bot.esperando_confirmacion_parcial is False


def test_modo_degradado_prueba_del_cable():
    def _pred_caida(d):
        return predecir_riesgo(d, ruta_modelo="modelos/no_existe.joblib")

    bot = ChatbotWhatsAppPapa(funcion_prediccion=_pred_caida)
    salida = bot.responder("Evalúa esta noche",
                           nuevos_datos=DATOS_COMPLETOS_ALTO)

    assert salida["estado"] == "degradado"
    assert salida["derivado"] is True
    assert salida["prediccion"]["probabilidades"] is None
    assert "respaldo" in salida["respuesta"].lower()
