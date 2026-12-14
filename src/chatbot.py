import json
import re
from typing import Any, Callable, Optional

from src.predecir import FEATURES, predecir_riesgo

MODELO_TRANSFORMER_DEFECTO = "google/flan-t5-small"

RECOMENDACIONES_BASE_PAPA = {
    0: (
        "Las condiciones actuales de tu parcela de papa en Huancayo son favorables. "
        "Te sugiero mantener el monitoreo habitual de la humedad del suelo y las temperaturas nocturnas."
    ),
    1: (
        "Se recomienda vigilancia preventiva en tu cultivo de papa en Huancayo. "
        "Conviene revisar la humedad del suelo, estar atento a descensos de temperatura en la madrugada "
        "y preparar un riego oportuno o cobertura si la parcela lo necesita."
    ),
    2: (
        "Tu parcela de papa en Huancayo presenta una condición crítica por helada o déficit hídrico "
        "(especialmente delicada en crecimiento o tuberización). Prioriza medidas urgentes de protección "
        "y consulta con un técnico agrónomo o los avisos oficiales de SENAMHI y ENFEN."
    ),
}

ETIQUETAS_ETAPA = {
    1: "siembra",
    2: "crecimiento vegetativo",
    3: "tuberización/floración",
    4: "maduración/cosecha",
}

PALABRAS_DERIVACION = (
    "plaga",
    "hongo",
    "tizón",
    "gorgojo",
    "fumigar",
    "pesticida",
    "fertilizante",
    "crédito",
    "seguro agrario",
    "emergencia",
    "abogado",
    "trámite",
)


def _es_texto_poco_claro(texto: str) -> bool:
    """Detecta entradas sin sentido evidente (ej. 'asssafdads' o '???')."""
    limpio = texto.strip().lower()
    if len(limpio) < 2:
        return True
    if not re.search(r"[a-zA-ZáéíóúÁÉÍÓÚñÑ]", limpio):
        return True
    if re.search(r"(?<![a-záéíóúñ])[bcdfghjklmnpqrstvwxyz]{6,}(?![a-záéíóúñ])", limpio):
        return True
    return False


def _formatear_respuesta_anclada(
    datos: dict[str, Any],
    prediccion: dict[str, Any],
    texto_transformer: Optional[str] = None,
    consulta_usuario: Optional[str] = None,
) -> str:
    """Construye una respuesta cercana al agricultor y anclada al resultado de predecir_riesgo."""
    etiqueta = prediccion.get("etiqueta", "NO DETERMINADO")
    riesgo = prediccion.get("riesgo")
    probs = prediccion.get("probabilidades")
    modo_degradado = bool(prediccion.get("modo_degradado", False))
    guia = RECOMENDACIONES_BASE_PAPA.get(
        riesgo,
        "Consulta con un técnico extensionista y revisa los avisos de SENAMHI y ENFEN.",
    )

    if modo_degradado or probs is None:
        return (
            "[Modo de respaldo activo] En este momento el motor principal de inteligencia artificial "
            f"no está disponible. Como medida preventiva para tu cultivo de papa en Huancayo: {guia} "
            "Para una evaluación detallada, acude a un ingeniero agrónomo o revisa los boletines de SENAMHI/ENFEN."
        )

    prob_principal = probs.get(etiqueta, 0.0) * 100
    etapa_txt = ETIQUETAS_ETAPA.get(
        int(datos.get("etapa_fenologica", 1)), "etapa registrada")
    cuerpo = texto_transformer.strip() if texto_transformer else guia

    saludo_consulta = (
        f"Sobre tu consulta (*\"{consulta_usuario.strip()}\"*), "
        if consulta_usuario
        else ""
    )

    return (
        f"{saludo_consulta}el nivel de riesgo agroclimático estimado para tu parcela de papa en Huancayo es "
        f"**{etiqueta}** (confianza del modelo: {prob_principal:.1f}%; distribución — "
        f"Bajo: {probs.get('BAJO', 0.0)*100:.1f}%, Moderado: {probs.get('MODERADO', 0.0)*100:.1f}%, "
        f"Alto: {probs.get('ALTO', 0.0)*100:.1f}%).\n\n"
        f"{cuerpo}\n\n"
        f"**Resumen de tu parcela:** cultivo en etapa de {etapa_txt}, temperatura mínima de "
        f"{datos.get('temp_min_c')} °C, humedad del suelo de {datos.get('humedad_suelo_pct')}%, "
        f"lluvia acumulada de {datos.get('precipitacion_acum_mm')} mm y anomalía térmica del mar (TSM) de "
        f"{datos.get('anomalia_tsm')} °C.\n\n"
        "*Nota: Esta orientación es referencial y no reemplaza los avisos oficiales de SENAMHI/ENFEN ni el criterio de un ingeniero agrónomo.*"
    )


class ChatbotRiesgoPapa:
    """Chatbot con Transformer local anclado a la predicción de la Red Neuronal (Ruta D)."""

    def __init__(
        self,
        nombre_modelo_hf: str = MODELO_TRANSFORMER_DEFECTO,
        generador_texto: Optional[Callable[[str], str]] = None,
        funcion_prediccion: Callable[[dict[str, Any]],
                                     dict[str, Any]] = predecir_riesgo,
    ) -> None:
        self.nombre_modelo_hf = nombre_modelo_hf
        self.funcion_prediccion = funcion_prediccion
        self._generador_texto = generador_texto
        self._pipeline_cargado = False

    def _obtener_generador(self) -> Optional[Callable[[str], str]]:
        """Carga perezosamente el modelo Transformer local de Hugging Face si no se inyectó uno."""
        if self._generador_texto is not None:
            return self._generador_texto
        if self._pipeline_cargado:
            return self._generador_texto

        self._pipeline_cargado = True
        try:
            from transformers import pipeline

            gen = pipeline("text2text-generation", model=self.nombre_modelo_hf)

            def _llamar_hf(prompt: str) -> str:
                salida = gen(prompt, max_new_tokens=96, do_sample=False)
                if isinstance(salida, list) and salida:
                    return str(salida[0].get("generated_text", "")).strip()
                return ""

            self._generador_texto = _llamar_hf
        except Exception:
            self._generador_texto = None
        return self._generador_texto

    def _generar_explicacion_transformer(
        self, mensaje_usuario: str, datos: dict[str, Any], prediccion: dict[str, Any]
    ) -> Optional[str]:
        """Genera explicación breve usando el Transformer local anclado al JSON de predicción."""
        generador = self._obtener_generador()
        if generador is None:
            return None

        contexto_json = json.dumps(
            {
                "cultivo": "papa",
                "region": "Huancayo",
                "entradas": datos,
                "prediccion_mlp": prediccion,
            },
            ensure_ascii=False,
        )
        prompt = (
            "Explica en español sencillo y breve el riesgo para un agricultor de papa en "
            "Huancayo usando SOLO este JSON. No inventes datos:\n"
            f"{contexto_json}\n"
            f"Consulta: {mensaje_usuario}\n"
            "Respuesta:"
        )
        try:
            texto = generador(prompt)
            return texto if texto else None
        except Exception:
            return None

    def responder(
        self,
        mensaje: str,
        datos_agroclimaticos: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Procesa una consulta del agricultor y devuelve respuesta, estado y metadatos."""
        texto_limpio = (mensaje or "").strip()
        if not texto_limpio:
            return {
                "estado": "incompleto",
                "derivado": False,
                "prediccion": None,
                "respuesta": (
                    "Aún no escribiste tu consulta. Cuéntame qué necesitas saber sobre tu cultivo de papa "
                    "en Huancayo y asegúrate de enviar los datos climáticos de tu parcela."
                ),
            }

        if any(p in texto_limpio.lower() for p in PALABRAS_DERIVACION) and not datos_agroclimaticos:
            return {
                "estado": "derivado",
                "derivado": True,
                "prediccion": None,
                "respuesta": (
                    "Tu consulta trata sobre plagas, aplicación de insumos o trámites agrarios, temas que están "
                    "fuera del alcance de este evaluador de riesgo climático. Te recomiendo acudir a un ingeniero "
                    "agrónomo o técnico extensionista local y revisar los canales oficiales de SENAMHI y ENFEN."
                ),
            }

        if not datos_agroclimaticos:
            return {
                "estado": "incompleto",
                "derivado": False,
                "prediccion": None,
                "respuesta": (
                    "Para evaluar el riesgo de tu cultivo de papa en Huancayo necesito los datos de tu parcela "
                    "(temperaturas máxima y mínima, lluvia acumulada, humedad relativa y del suelo, condición de "
                    "El Niño y etapa del cultivo). Si estás usando la aplicación web, activa la casilla "
                    "**'Enviar los 8 parámetros agroclimáticos'** antes de consultar; si aún no cuentas con estas "
                    "mediciones, consulta con un técnico local o los reportes del SENAMHI."
                ),
            }

        faltantes = [
            col for col in FEATURES if col not in datos_agroclimaticos or datos_agroclimaticos[col] is None
        ]
        if faltantes:
            return {
                "estado": "incompleto",
                "derivado": False,
                "prediccion": None,
                "respuesta": (
                    "Todavía faltan algunos datos de la parcela para calcular el riesgo. "
                    "Por favor completa todos los campos climáticos y del cultivo e inténtalo nuevamente."
                ),
            }

        try:
            datos_validados = {col: float(
                datos_agroclimaticos[col]) for col in FEATURES}
            datos_validados["fase_el_nino"] = int(
                round(datos_validados["fase_el_nino"]))
            datos_validados["etapa_fenologica"] = int(
                round(datos_validados["etapa_fenologica"]))
        except (ValueError, TypeError):
            return {
                "estado": "invalido",
                "derivado": False,
                "prediccion": None,
                "respuesta": (
                    "Uno o más valores ingresados no tienen formato numérico válido. "
                    "Verifica las temperaturas, porcentajes de humedad, lluvia y etapa del cultivo."
                ),
            }

        if _es_texto_poco_claro(texto_limpio):
            return {
                "estado": "ambiguo",
                "derivado": False,
                "prediccion": None,
                "respuesta": (
                    f"No logré comprender el mensaje '{texto_limpio}'. "
                    "Escríbeme tu consulta con claridad (por ejemplo: riesgo por heladas, necesidad de riego o cuidados del cultivo)."
                ),
            }

        prediccion = self.funcion_prediccion(datos_validados)
        explicacion_hf = None
        if not prediccion.get("modo_degradado", False):
            explicacion_hf = self._generar_explicacion_transformer(
                texto_limpio, datos_validados, prediccion
            )

        respuesta_final = _formatear_respuesta_anclada(
            datos=datos_validados,
            prediccion=prediccion,
            texto_transformer=explicacion_hf,
            consulta_usuario=texto_limpio,
        )

        return {
            "estado": "degradado" if prediccion.get("modo_degradado") else "ok",
            "derivado": bool(prediccion.get("modo_degradado")),
            "prediccion": prediccion,
            "respuesta": respuesta_final,
        }


if __name__ == "__main__":
    bot = ChatbotRiesgoPapa()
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
    resultado = bot.responder(
        "¿Qué debo hacer esta noche con mi cultivo de papa?", caso_critico
    )
    print("\n--- DEMO CHATBOT RUTA D ---")
    print("Estado:", resultado["estado"])
    print("Respuesta:", resultado["respuesta"])
