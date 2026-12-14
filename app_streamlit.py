import time
import streamlit as st

from src.chatbot import ChatbotRiesgoPapa
from src.predecir import predecir_riesgo

st.set_page_config(
    page_title="Riesgo Agroclimático Papa - Huancayo",
    page_icon="🥔",
    layout="wide",
)


@st.cache_resource
def obtener_chatbot_normal() -> ChatbotRiesgoPapa:
    """Mantiene en caché la instancia del chatbot para evitar recargar el Transformer en cada clic."""
    return ChatbotRiesgoPapa()


st.title("🥔 Asistente de Riesgo Agroclimático para Papa — Huancayo")
st.caption(
    "Ruta D: Red Neuronal (MLPClassifier) + Chatbot con Transformer local (Hugging Face). "
    "Herramienta orientativa; no reemplaza avisos oficiales de SENAMHI/ENFEN ni criterio agronómico."
)

with st.sidebar:
    st.header("Parámetros de la Parcela")
    st.caption("Ingresa los 8 valores de tu ficha de evaluación:")

    anomalia_tsm = st.number_input(
        "Anomalía TSM (°C)",
        min_value=-2.0,
        max_value=4.0,
        value=0.0,
        step=0.1,
        help="Índice oceánico ONI (°C). Valores >= 0.5 indican condiciones El Niño.",
    )
    fase_el_nino = st.selectbox(
        "Fase El Niño (0: Neutro, 1: Débil, 2: Moderado, 3: Fuerte)",
        options=[0, 1, 2, 3],
        index=0,
    )
    precipitacion_acum_mm = st.number_input(
        "Precipitación acumulada (mm)",
        min_value=0.0,
        max_value=200.0,
        value=40.0,
        step=1.0,
    )
    temp_max_c = st.number_input(
        "Temperatura máxima (°C)",
        min_value=0.0,
        max_value=40.0,
        value=20.0,
        step=0.5,
    )
    temp_min_c = st.number_input(
        "Temperatura mínima (°C)",
        min_value=-15.0,
        max_value=25.0,
        value=5.0,
        step=0.5,
    )
    humedad_relativa_pct = st.number_input(
        "Humedad relativa (%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        step=1.0,
    )
    humedad_suelo_pct = st.number_input(
        "Humedad del suelo (%)",
        min_value=0.0,
        max_value=100.0,
        value=45.0,
        step=1.0,
    )
    etapa_fenologica = st.selectbox(
        "Etapa fenológica de la papa",
        options=[1, 2, 3, 4],
        index=0,
        format_func=lambda x: {
            1: "1 - Siembra",
            2: "2 - Crecimiento vegetativo",
            3: "3 - Tuberización/Floración",
            4: "4 - Maduración/Cosecha",
        }[x],
        help=(
            "Fase del ciclo de vida de la papa: 1 (Siembra), 2 (Crecimiento vegetativo), "
            "3 (Tuberización/Floración, muy sensible a heladas y sequía) y 4 (Maduración/Cosecha)."
        ),
    )
    st.caption(
        "Etapa fenológica: fase de desarrollo del cultivo; la tuberización (3) es la más sensible a heladas y sequía."
    )

    st.divider()
    simular_caida = st.checkbox(
        "Simular desconexión de la Red Neuronal ('Prueba del cable')",
        value=False,
    )

col_izq, col_der = st.columns([1.2, 1])

with col_izq:
    st.subheader("Consulta al Asistente")
    mensaje_usuario = st.text_area(
        "Escribe tu consulta sobre tu parcela de papa en Huancayo",
        value="¿Qué nivel de riesgo tiene mi cultivo de papa y qué debo tener en cuenta hoy?",
        height=100,
    )
    incluir_datos = st.checkbox(
        "Enviar los 8 parámetros agroclimáticos de la barra lateral",
        value=True,
    )
    consultar = st.button("Evaluar riesgo y consultar", type="primary")

with col_der:
    st.subheader("Privacidad y Alcance")
    st.info(
        "Los datos ingresados se procesan en memoria durante la sesión sin guardar información "
        "personal ni ubicación privada de parcelas."
    )

if consultar:
    t_inicio = time.perf_counter()

    datos_payload = (
        {
            "anomalia_tsm": anomalia_tsm,
            "fase_el_nino": fase_el_nino,
            "precipitacion_acum_mm": precipitacion_acum_mm,
            "temp_max_c": temp_max_c,
            "temp_min_c": temp_min_c,
            "humedad_relativa_pct": humedad_relativa_pct,
            "humedad_suelo_pct": humedad_suelo_pct,
            "etapa_fenologica": etapa_fenologica,
        }
        if incluir_datos
        else None
    )

    if simular_caida:
        def _prediccion_desconectada(d):
            return predecir_riesgo(d, ruta_modelo="modelos/modelo_desconectado_prueba.joblib")

        bot = ChatbotRiesgoPapa(funcion_prediccion=_prediccion_desconectada)
    else:
        bot = obtener_chatbot_normal()

    with st.spinner("Evaluando riesgo y redactando orientación..."):
        resultado = bot.responder(mensaje_usuario, datos_payload)

    tiempo_respuesta_s = time.perf_counter() - t_inicio

    st.divider()
    st.markdown(
        f"**Estado del flujo:** `{resultado['estado']}` | "
        f"**Derivado:** `{resultado['derivado']}` | "
        f"**Tiempo desde clic:** `{tiempo_respuesta_s:.2f} s`"
    )
    st.write(resultado["respuesta"])

    if resultado.get("prediccion"):
        with st.expander("Ver detalle técnico de la predicción (JSON)"):
            st.json(resultado["prediccion"])
