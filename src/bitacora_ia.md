
---

### 2. `bitacora_ia.md` (listo para guardar en la raíz del proyecto)

```markdown
# Bitácora de Uso de Asistencia con IA

Este registro documenta de forma transparente cómo se utilizó la asistencia de IA durante el desarrollo del sistema de predicción de riesgo agroclimático para cultivos de papa en Huancayo (Ruta D), manteniendo la autoría, verificación técnica y toma de decisiones del equipo/autor.

## Principios aplicados

1. **Verificación y ejecución local:** Todo código generado o refinado con apoyo de IA fue revisado, ejecutado localmente en Python y validado mediante pruebas automatizadas (`pytest`) y pruebas manuales.
2. **Enfoque en el problema real:** Se delimitó el sistema al cultivo de papa en Huancayo ante El Niño, priorizando *Recall* y *F2-Score* en *Riesgo Alto* para evitar falsos negativos críticos.
3. **Control de alucinaciones y privacidad:** No se utilizaron datos personales de agricultores; el chatbot se ancló (*grounding*) a la salida estructurada de `src/predecir.py` y se implementó modo degradado ante fallos.

---

## Registro cronológico de iteraciones con IA

| Etapa / Hito | Apoyo recibido de la IA | Validación y decisiones tomadas por el autor |
| :--- | :--- | :--- |
| **Definición del problema, alcance y métricas (E1–E2)** | Estructura de contextualización agroclimática para Huancayo/Valle del Mantaro, justificación de *Recall*/*F2-Score* en *Riesgo Alto* y organización de referencias bibliográficas. | Se revisó y ajustó la coherencia agronómica del cultivo de papa y el alcance orientativo frente a SENAMHI/ENFEN. |
| **Generación de datos y entrenamiento de `MLPClassifier` (E3–E4)** | Propuesta de esquema de 8 variables + objetivo, partición estratificada (`70/15/15`) con `StandardScaler` ajustado solo en entrenamiento, líneas base y generación de gráficas. | Se ejecutó `src/datos.py` y `src/entrenar_modelo.py`, verificando artefactos en `modelos/`, ficha JSON y gráficas en `docs/graficas/`[cite: 19]. |
| **Inferencia, modo degradado y chatbot con *Transformers* (E5)** | Diseño del contrato JSON en `src/predecir.py`, respaldo determinista («prueba del cable») y clase `ChatbotRiesgoPapa` con `google/flan-t5-small`, validación de entradas y derivación. | Se ejecutó `python -m src.chatbot` y se validó con una batería de 20 casos en `tests/test_chatbot.py` mediante `pytest`[cite: 14, 19]. |
| **Interfaz en Streamlit y pruebas con 5 usuarios (E6)** | Implementación de `app_streamlit.py`, medición de tiempo desde el clic (`time.perf_counter`), tarjetas de escenarios simulados y tabla de evaluación para 5 usuarios. | Se movió `app_streamlit.py` a la raíz, se aplicó la prueba a 5 estudiantes y se refinaron los mensajes para reducir el tono técnico/rígido[cite: 14, 19]. |
| **Documentación y preparación del informe final (E7–E8)** | Redacción borrador de `README.md`, `bitacora_ia.md`, organización de anexos y preparación para el informe en LaTeX. | Pendiente de consolidar todas las capturas de evidencia, redactar el cierre de las secciones finales y compilar el PDF final. |
