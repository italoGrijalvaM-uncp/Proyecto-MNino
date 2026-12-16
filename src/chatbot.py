from typing import Any, Callable, Optional

from src.predecir import FEATURES, predecir_riesgo

MODELO_TRANSFORMER_DEFECTO = "google/flan-t5-small"

SALUDO_INICIAL_BOT = (
    "Hola, bienvenido al chatbot de riesgo agroclimático; introduce tu consulta o "
    "parámetros sobre tu parcela y del entorno para poder ayudarte a predecir las "
    "medidas de riesgo a tomar."
)

PALABRAS_DERIVACION = (
    "hongo",
    "hongos",
    "plaga",
    "plagas",
    "tizón",
    "tizon",
    "fumigar",
    "fumigación",
    "insecticida",
    "fungicida",
    "trámite",
    "tramite",
    "seguro agrario",
)

FRASES_CONFIRMACION_PARCIAL = (
    "hazlo con los datos",
    "con lo que tienes",
    "con los datos que hay",
    "predice igual",
    "haz la predicción",
    "haz la prediccion",
    "con los que faltan",
    "así nomás",
    "asi nomas",
)

NOMBRES_AMIGABLES = {
    "anomalia_tsm": "anomalía de TSM (°C)",
    "fase_el_nino": "fase de El Niño (0 a 3)",
    "precipitacion_acum_mm": "lluvia acumulada (mm)",
    "temp_max_c": "temperatura máxima (°C)",
    "temp_min_c": "temperatura mínima (°C)",
    "humedad_relativa_pct": "humedad relativa (%)",
    "humedad_suelo_pct": "humedad del suelo (%)",
    "etapa_fenologica": "etapa fenológica (1 a 4)",
}

VALORES_DEFECTO_PARCIAL = {
    "anomalia_tsm": 0.0,
    "fase_el_nino": 0,
    "precipitacion_acum_mm": 25.0,
    "temp_max_c": 20.0,
    "temp_min_c": 4.0,
    "humedad_relativa_pct": 55.0,
    "humedad_suelo_pct": 40.0,
    "etapa_fenologica": 2,
}

RECOMENDACIONES_BASE_PAPA = {
    0: (
        "Por ahora el escenario para tu papa en Huancayo se ve tranquilo. "
        "Solo sigue controlando humedad del suelo y frío en la madrugada."
    ),
    1: (
        "Ojo, hay señal de precaución moderada en tu parcela. "
        "Revisa humedad del suelo, madrugadas frías y ten listo un riego o abrigo si hace falta."
    ),
    2: (
        "Cuidado, el riesgo es ALTO para tu papa en Huancayo (especialmente en crecimiento o tuberización). "
        "Activa medidas urgentes contra helada o falta de agua y revisa SENAMHI/ENFEN o con un técnico."
    ),
}

ETIQUETAS_ETAPA = {
    1: "siembra",
    2: "crecimiento vegetativo",
    3: "tuberización/floración",
    4: "maduración/cosecha",
}


class ChatbotWhatsAppPapa:
    """Chat fluido estilo mensajería anclado a predecir_riesgo y con manejo de faltantes."""

    def __init__(
        self,
        funcion_prediccion: Callable[[dict[str, Any]],
                                     dict[str, Any]] = predecir_riesgo,
    ) -> None:
        self.funcion_prediccion = funcion_prediccion
        self.historial: list[dict[str, str]] = [
            {"role": "assistant", "content": SALUDO_INICIAL_BOT}
        ]
        self.datos_acumulados: dict[str, Any] = {}
        self.esperando_confirmacion_parcial: bool = False

    def reiniciar_conversacion(self) -> None:
        self.historial = [{"role": "assistant", "content": SALUDO_INICIAL_BOT}]
        self.datos_acumulados = {}
        self.esperando_confirmacion_parcial = False

    def _registrar_turno(self, rol: str, texto: str) -> None:
        self.historial.append({"role": rol, "content": texto})

    def _faltantes(self, datos: dict[str, Any]) -> list[str]:
        return [col for col in FEATURES if datos.get(col) is None]

    def _formatear_prediccion_whatsapp(
        self,
        datos: dict[str, Any],
        prediccion: dict[str, Any],
        faltantes_usados: list[str],
    ) -> str:
        etiqueta = prediccion.get("etiqueta", "NO DETERMINADO")
        riesgo = prediccion.get("riesgo")
        probs = prediccion.get("probabilidades")
        modo_degradado = bool(prediccion.get("modo_degradado", False))
        guia = RECOMENDACIONES_BASE_PAPA.get(
            riesgo,
            "Revisa los avisos de SENAMHI/ENFEN o consulta con un técnico agrónomo.",
        )

        if modo_degradado or probs is None:
            return (
                "El modelo principal está en modo de respaldo ahora mismo, así que te doy una guía prudente:\n"
                f"{guia}\n"
                "Dato orientativo; no reemplaza a SENAMHI/ENFEN ni a un especialista."
            )

        conf = probs.get(etiqueta, 0.0) * 100
        etapa_txt = ETIQUETAS_ETAPA.get(
            int(datos.get("etapa_fenologica", 2)), "etapa actual"
        )
        aviso_parcial = ""
        if faltantes_usados:
            nombres = ", ".join(NOMBRES_AMIGABLES.get(c, c)
                                for c in faltantes_usados)
            aviso_parcial = f"\n(Nota: completé por defecto {nombres}, así que es aún más orientativo.)"

        return (
            f"Listo, con esos datos el riesgo estimado para tu papa es *{etiqueta}* ({conf:.1f}%).\n"
            f"{guia}\n"
            f"Resumen: etapa de {etapa_txt}, T. mín. {datos.get('temp_min_c')} °C, "
            f"lluvia {datos.get('precipitacion_acum_mm')} mm y humedad de suelo {datos.get('humedad_suelo_pct')}%."
            f"{aviso_parcial}\n"
            "_Referencial; no reemplaza SENAMHI/ENFEN ni criterio agronómico._"
        )

    def responder(
        self,
        mensaje: str,
        nuevos_datos: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        texto = (mensaje or "").strip()
        if not texto and not nuevos_datos:
            msg = "Cuéntame qué pasa en tu parcela o pásame los datos del clima y del cultivo."
            self._registrar_turno("assistant", msg)
            return {"estado": "incompleto", "derivado": False, "prediccion": None, "respuesta": msg}

        if texto:
            self._registrar_turno("user", texto)

        bajo = texto.lower()

        # 1. Derivación directa si el tema es hongos, plagas, fumigación o trámites
        if any(p in bajo for p in PALABRAS_DERIVACION):
            msg = (
                "No puedo ayudarte con esa consulta: temas de hongos, plagas, fumigación o trámites "
                "están fuera de lo que evalúa este bot de riesgo agroclimático. "
                "Te conviene verlo con un ingeniero agrónomo o técnico local y revisar SENAMHI/ENFEN."
            )
            self._registrar_turno("assistant", msg)
            return {"estado": "derivado", "derivado": True, "prediccion": None, "respuesta": msg}

        # 2. Mezclar parámetros que lleguen en este turno
        if nuevos_datos:
            for col in FEATURES:
                if col in nuevos_datos and nuevos_datos[col] is not None:
                    self.datos_acumulados[col] = nuevos_datos[col]

        faltantes = self._faltantes(self.datos_acumulados)
        quiere_forzar = any(f in bajo for f in FRASES_CONFIRMACION_PARCIAL)

        # 3. Si faltan parámetros y el usuario no pidió predecir con faltantes aún
        if faltantes and not (quiere_forzar and self.esperando_confirmacion_parcial):
            self.esperando_confirmacion_parcial = True
            lista_faltantes = ", ".join(
                NOMBRES_AMIGABLES.get(c, c) for c in faltantes)
            if len(faltantes) == len(FEATURES):
                msg = (
                    "Para calcular el riesgo de tu parcela necesito datos como temperatura mínima y máxima, "
                    "lluvia, humedad del suelo y etapa del cultivo. ¿Me los pasas o quieres que haga "
                    "una predicción con los datos faltantes usando valores por defecto?"
                )
            else:
                msg = (
                    f"Anotado lo que tenemos hasta ahora. Para afinar más me faltan: {lista_faltantes}. "
                    "¿Me los compartes o prefieres que haga la predicción con los datos faltantes?"
                )
            self._registrar_turno("assistant", msg)
            return {
                "estado": "incompleto",
                "derivado": False,
                "prediccion": None,
                "faltantes": faltantes,
                "respuesta": msg,
            }

        # 4. Completar faltantes si el usuario confirmó predecir con datos parciales
        usados_defecto: list[str] = []
        datos_a_usar = dict(self.datos_acumulados)
        if faltantes:
            for col in faltantes:
                datos_a_usar[col] = VALORES_DEFECTO_PARCIAL[col]
                usados_defecto.append(col)

        try:
            datos_validados = {col: float(
                datos_a_usar[col]) for col in FEATURES}
            datos_validados["fase_el_nino"] = int(
                round(datos_validados["fase_el_nino"]))
            datos_validados["etapa_fenologica"] = int(
                round(datos_validados["etapa_fenologica"]))
        except (ValueError, TypeError):
            msg = "Hay algún valor numérico que no logré leer bien; revísalo y me cuentas de nuevo."
            self._registrar_turno("assistant", msg)
            return {"estado": "invalido", "derivado": False, "prediccion": None, "respuesta": msg}

        self.esperando_confirmacion_parcial = False
        prediccion = self.funcion_prediccion(datos_validados)
        msg = self._formatear_prediccion_whatsapp(
            datos_validados, prediccion, usados_defecto
        )
        self._registrar_turno("assistant", msg)
        return {
            "estado": "degradado" if prediccion.get("modo_degradado") else "ok",
            "derivado": bool(prediccion.get("modo_degradado")),
            "prediccion": prediccion,
            "respuesta": msg,
        }
