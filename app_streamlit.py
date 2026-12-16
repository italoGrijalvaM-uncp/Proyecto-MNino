import base64
import re
import time
from pathlib import Path
from typing import Any

import streamlit as st

from src.chatbot import ChatbotWhatsAppPapa
from src.predecir import predecir_riesgo

st.set_page_config(
    page_title="Asistente Papa — Huancayo",
    page_icon="🌱",
    layout="wide",
)

DESCRIPCION_CORTA = (
    "Conversa de forma natural sobre tu parcela de papa en Huancayo, "
    "clima, humedad o etapa del cultivo. Orientativo; no reemplaza a SENAMHI/ENFEN."
)

PARAMETROS_TEXTO = (
    "Datos que puedes mencionar en el chat: anomalía TSM (°C), fase El Niño (0–3), "
    "lluvia acumulada (mm), temp. máxima (°C), temp. mínima (°C), humedad relativa (%), "
    "humedad del suelo (%) y etapa fenológica (1: Siembra, 2: Crecimiento, 3: Tuberización, 4: Cosecha)."
)


def _cargar_fondo_base64(ruta_relativa: str) -> str | None:
    ruta = Path(__file__).parent / ruta_relativa
    if not ruta.exists():
        return None
    datos = ruta.read_bytes()
    return base64.b64encode(datos).decode("utf-8")


def _construir_css(fondo_b64: str | None) -> str:
    fondo_regla = (
        f"""
        .stApp, [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/jpeg;base64,{fondo_b64}") !important;
            background-size: cover !important;
            background-position: center !important;
            background-attachment: fixed !important;
        }}
        """
        if fondo_b64
        else """
        .stApp, [data-testid="stAppViewContainer"] {
            background-color: #F6F1E9 !important;
        }
        """
    )

    return f"""
    <style>
        {fondo_regla}

        [data-testid="stHeader"] {{
            background: rgba(246, 241, 233, 0.75) !important;
        }}

        p, span, label, div, li, .stMarkdown, .stCaption {{
            color: #24201D;
        }}

        .topbar-card {{
            background-color: rgba(255, 253, 249, 0.92);
            border: 1px solid #E6DDD0;
            border-radius: 16px;
            padding: 14px 22px;
            margin-bottom: 12px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            backdrop-filter: blur(4px);
        }}
        .brand-title {{
            font-size: 1.25rem;
            font-weight: 700;
            color: #24201D !important;
            margin: 0;
        }}
        .brand-sub {{
            font-size: 0.85rem;
            color: #6A615A !important;
            margin: 0;
        }}
        .nav-pills {{
            display: flex;
            gap: 8px;
            align-items: center;
            font-size: 0.85rem;
        }}
        .nav-pill-active {{
            background-color: #EFE6D8;
            color: #24201D !important;
            font-weight: 600;
            padding: 5px 12px;
            border-radius: 999px;
        }}
        .nav-pill {{
            color: #6A615A !important;
            padding: 5px 10px;
        }}

        .param-pill {{
            background-color: rgba(242, 234, 224, 0.92);
            border: 1px solid #E0D4C3;
            border-radius: 12px;
            padding: 10px 14px;
            font-size: 0.84rem;
            color: #3A342F !important;
            margin-bottom: 14px;
        }}

        .hero-box {{
            background-color: rgba(255, 253, 249, 0.92);
            border: 1px solid #E6DDD0;
            border-radius: 20px;
            padding: 24px;
            backdrop-filter: blur(4px);
        }}
        .hero-eyebrow {{
            font-size: 0.72rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #8A6D4B !important;
            font-weight: 700;
            margin-bottom: 8px;
        }}
        .hero-title {{
            font-size: 1.95rem;
            line-height: 1.15;
            font-weight: 700;
            color: #24201D !important;
            margin-bottom: 12px;
        }}
        .hero-desc {{
            font-size: 0.94rem;
            color: #574F49 !important;
            margin-bottom: 16px;
        }}
        .feature-item {{
            padding: 10px 0;
            border-top: 1px solid #EFE7DA;
            font-size: 0.89rem;
            color: #2E2925 !important;
        }}

        /* Contenedor deslizable del chat */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: rgba(255, 253, 249, 0.92) !important;
            border: 1px solid #E6DDD0 !important;
            border-radius: 18px !important;
        }}

        [data-testid="stChatMessage"] {{
            background-color: #FAF6F0 !important;
            border: 1px solid #EAE1D3 !important;
            border-radius: 14px !important;
            padding: 10px 14px !important;
            margin-bottom: 8px !important;
        }}
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] span,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] em,
        [data-testid="stChatMessage"] strong {{
            color: #24201D !important;
        }}

        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] textarea {{
            background-color: #FFFDF9 !important;
            color: #24201D !important;
            border-color: #DFD3C2 !important;
        }}
        [data-testid="stChatInput"] textarea::placeholder {{
            color: #7D736B !important;
        }}
        [data-testid="stChatInput"] button {{
            background-color: #8A6D4B !important;
            color: #FFFDF9 !important;
            border-radius: 10px !important;
        }}

        .stButton > button {{
            background-color: rgba(239, 230, 216, 0.95) !important;
            color: #24201D !important;
            border: 1px solid #D8C9B4 !important;
            border-radius: 12px !important;
            font-weight: 600 !important;
        }}
        .stButton > button:hover {{
            background-color: #E4D7C3 !important;
            color: #1E1A17 !important;
        }}

        [data-testid="stCheckbox"] label,
        [data-testid="stCheckbox"] span {{
            color: #24201D !important;
        }}
    </style>
    """


def extraer_parametros_desde_texto(texto: str) -> dict[str, Any]:
    """Extrae valores básicos mencionados en lenguaje natural dentro del chat."""
    t = texto.lower()
    extraidos: dict[str, Any] = {}

    m = re.search(
        r"(?:t\.?\s*m[ií]n(?:ima)?|m[ií]nima|helada(?:\s+de)?)\s*(?:de|:|=)?\s*(-?\d+(?:[.,]\d+)?)",
        t,
    )
    if m:
        extraidos["temp_min_c"] = float(m.group(1).replace(",", "."))

    m = re.search(
        r"(?:t\.?\s*m[aá]x(?:ima)?|m[aá]xima)\s*(?:de|:|=)?\s*(-?\d+(?:[.,]\d+)?)",
        t,
    )
    if m:
        extraidos["temp_max_c"] = float(m.group(1).replace(",", "."))

    m = re.search(
        r"(?:lluvia|precipitaci[oó]n)\s*(?:de|:|=)?\s*(\d+(?:[.,]\d+)?)\s*(?:mm)?",
        t,
    )
    if m:
        extraidos["precipitacion_acum_mm"] = float(
            m.group(1).replace(",", "."))

    m = re.search(
        r"(?:humedad\s*(?:del\s*)?suelo|suelo)\s*(?:de|:|=)?\s*(\d+(?:[.,]\d+)?)\s*%?",
        t,
    )
    if m:
        extraidos["humedad_suelo_pct"] = float(m.group(1).replace(",", "."))

    m = re.search(
        r"(?:humedad\s*relativa|hr)\s*(?:de|:|=)?\s*(\d+(?:[.,]\d+)?)\s*%?",
        t,
    )
    if m:
        extraidos["humedad_relativa_pct"] = float(m.group(1).replace(",", "."))

    m = re.search(
        r"(?:tsm|anomal[ií]a)\s*(?:de|:|=)?\s*(-?\d+(?:[.,]\d+)?)",
        t,
    )
    if m:
        extraidos["anomalia_tsm"] = float(m.group(1).replace(",", "."))

    m = re.search(
        r"(?:fase(?:\s*(?:el)?\s*ni[ñn]o)?|ni[ñn]o)\s*(?:fase\s*)?(?:de|:|=)?\s*([0-3])",
        t,
    )
    if m:
        extraidos["fase_el_nino"] = int(m.group(1))
    elif "niño fuerte" in t or "nino fuerte" in t:
        extraidos["fase_el_nino"] = 3
    elif "niño moderado" in t or "nino moderado" in t:
        extraidos["fase_el_nino"] = 2
    elif "niño débil" in t or "niño debil" in t or "nino debil" in t:
        extraidos["fase_el_nino"] = 1
    elif "neutro" in t:
        extraidos["fase_el_nino"] = 0

    m = re.search(
        r"(?:etapa(?:\s*fenol[oó]gica)?)\s*(?:de|:|=)?\s*([1-4])",
        t,
    )
    if m:
        extraidos["etapa_fenologica"] = int(m.group(1))
    elif "siembra" in t:
        extraidos["etapa_fenologica"] = 1
    elif "crecimiento" in t:
        extraidos["etapa_fenologica"] = 2
    elif "tuberizaci" in t or "floraci" in t:
        extraidos["etapa_fenologica"] = 3
    elif "cosecha" in t or "maduraci" in t:
        extraidos["etapa_fenologica"] = 4

    return extraidos


def _crear_chatbot(simular_caida: bool) -> ChatbotWhatsAppPapa:
    if simular_caida:
        def _pred_caida(d):
            return predecir_riesgo(
                d, ruta_modelo="modelos/modelo_desconectado_prueba.joblib"
            )

        return ChatbotWhatsAppPapa(funcion_prediccion=_pred_caida)
    return ChatbotWhatsAppPapa()


fondo_b64 = _cargar_fondo_base64("assets/hojas_chatbot.jpeg")
st.markdown(_construir_css(fondo_b64), unsafe_allow_html=True)

if "chatbot_app" not in st.session_state:
    st.session_state.chatbot_app = _crear_chatbot(False)
if "simular_caida_act" not in st.session_state:
    st.session_state.simular_caida_act = False

bot: ChatbotWhatsAppPapa = st.session_state.chatbot_app

st.markdown(
    """
    <div class="topbar-card">
        <div>
            <p class="brand-title">🌱 PapaHuancayo</p>
            <p class="brand-sub">Asistente agroclimático conversacional · Valle del Mantaro</p>
        </div>
        <div class="nav-pills">
            <span class="nav-pill-active">Chat</span>
            <span class="nav-pill">Parámetros en texto</span>
            <span class="nav-pill">Privacidad en sesión</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(DESCRIPCION_CORTA)
st.markdown(
    f'<div class="param-pill">{PARAMETROS_TEXTO}</div>', unsafe_allow_html=True)

col_izq, col_der = st.columns([0.88, 1.52], gap="large")

with col_izq:
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-eyebrow">Asistente para cultivo de papa</div>
            <div class="hero-title">Decisiones claras en tu parcela</div>
            <div class="hero-desc">
                Cuéntame qué pasa en tu cultivo o dime los valores que tengas a la mano;
                si falta alguno, te pregunto o podemos estimar con lo disponible.
            </div>
            <div class="feature-item">🌿 <strong>Guía práctica:</strong> enfocada en papa en Huancayo y El Niño.</div>
            <div class="feature-item">💬 <strong>Datos en chat:</strong> sin formularios ni campos de entrada aparte.</div>
            <div class="feature-item">🔒 <strong>Privacidad:</strong> todo se procesa en memoria durante la sesión.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.session_state.simular_caida_act = st.checkbox(
        "Simular caída del modelo ('Prueba del cable')",
        value=st.session_state.simular_caida_act,
    )
    if st.button("Nueva conversación", use_container_width=True):
        st.session_state.chatbot_app = _crear_chatbot(
            st.session_state.simular_caida_act)
        st.rerun()

    if bot.datos_acumulados:
        with st.expander("Datos captados en la conversación"):
            st.json(bot.datos_acumulados)

with col_der:
    # Caja deslizable con scroll interno para no tener que bajar toda la página
    with st.container(height=420):
        for turno in bot.historial:
            with st.chat_message(turno["role"]):
                st.markdown(turno["content"])

    prompt_usuario = st.chat_input(
        "Escribe aquí tu consulta o los datos de tu parcela..."
    )

    if prompt_usuario is not None:
        t_inicio = time.perf_counter()
        datos_extraidos = extraer_parametros_desde_texto(prompt_usuario)

        if st.session_state.simular_caida_act:
            def _pred_caida(d):
                return predecir_riesgo(
                    d, ruta_modelo="modelos/modelo_desconectado_prueba.joblib"
                )

            bot.funcion_prediccion = _pred_caida
        else:
            bot.funcion_prediccion = predecir_riesgo

        with st.spinner("Pensando..."):
            resultado = bot.responder(
                prompt_usuario,
                nuevos_datos=datos_extraidos if datos_extraidos else None,
            )

        _ = time.perf_counter() - t_inicio
        st.rerun()
