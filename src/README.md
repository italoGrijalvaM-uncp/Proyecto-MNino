# Sistema de Predicción de Riesgo Agroclimático en Cultivos de Papa — Huancayo

Prototipo académico implementado bajo la **Ruta D**, que combina una **Red Neuronal Artificial (`MLPClassifier` de `scikit-learn`)** como capacidad principal para estimar el nivel de riesgo agroclimático ante El Niño en parcelas de papa (*Solanum tuberosum*) en Huancayo / Valle del Mantaro, con un **Chatbot basado en *Transformers* local (`google/flan-t5-small` vía Hugging Face)** como capacidad secundaria de explicación conversacional, manejo de consultas incompletas/ambiguas, derivación y modo degradado («prueba del cable»).

> **Aviso de alcance y privacidad:** Esta herramienta es de carácter orientativo y académico; **no reemplaza** los avisos oficiales de **SENAMHI** o **ENFEN** ni el criterio de un ingeniero agrónomo o técnico extensionista. Los datos se generan de forma sintética en Python y se procesan en memoria sin almacenar información personal ni geolocalización privada de productores.

---

## Estructura del repositorio

* `src/datos.py`: Generación del dataset sintético agroclimático para Huancayo (`datos/datos_huancayo.csv`) y reglas físicas/agronómicas base.
* `src/entrenar_modelo.py`: Partición estratificada (`70%` entrenamiento, `15%` validación, `15%` prueba) sin fuga de datos, escalado con `StandardScaler`, comparación frente a líneas base (`DummyClassifier`, `LogisticRegression`), entrenamiento de `MLPClassifier`, generación de gráficas en `docs/graficas/` y guardado de artefactos en `modelos/`.
* `src/predecir.py`: Módulo de inferencia que carga `modelo_mlp_papa.joblib` y `scaler_papa.joblib`, devuelve el contrato JSON estructurado y activa el respaldo determinista conservador (`modo_degradado=True`, `probabilidades=None`) ante fallos.
* `src/chatbot.py`: Implementación de `ChatbotRiesgoPapa` con validación de esquema, derivación fuera de alcance, anclaje (*grounding*) al JSON de predicción y uso local de `google/flan-t5-small`.
* `app_streamlit.py`: Interfaz web interactiva con Streamlit para ingresar parámetros, medir tiempos desde el clic y probar el modo degradado.
* `tests/`: Suite de pruebas automatizadas con `pytest` (`test_datos.py`, `test_entrenar_modelo.py`, `test_predecir.py`, `test_chatbot.py`).
* `pyproject.toml` / `requirements.txt`: Configuración del proyecto, dependencias y ajustes de `pytest`.

---

## Requisitos e instalación

Asegúrate de contar con **Python 3.9 o superior** (se recomienda usar un entorno virtual `.venv`):

```bash
python -m venv .venv
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Linux / macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"

```

# Ejecucion paso a paso

## Generar el dataset sintetico:
```bash
python -m src.datos   
```
esto creará datos_huancayo.csv en la carpeta datos
## Entrenar el modelo y generar métricas y gráficas
--- 
```bash
python -m src.entrenar_modelo  
```
## probar la inferencia  y chatbot por consola 
```bash
python -m src.predecir
python -m src.chatbot
```
## Ejecutar la interfaz con Streamlit

```bash
streamlit run app_streamlit.py
```

## Ejecutar las pruebas automatizadas con pytest

```bash
pytest
```
