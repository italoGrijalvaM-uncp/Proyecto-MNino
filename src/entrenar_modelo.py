import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "anomalia_tsm",
    "fase_el_nino",
    "precipitacion_acum_mm",
    "temp_max_c",
    "temp_min_c",
    "humedad_relativa_pct",
    "humedad_suelo_pct",
    "etapa_fenologica",
]
TARGET = "nivel_riesgo"
CLASE_CRITICA = 2  # Riesgo Alto


def f2_score_clase_critica(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calcula F2-Score enfocado en la clase de Riesgo Alto (clase 2)."""
    y_t = (y_true == CLASE_CRITICA).astype(int)
    y_p = (y_pred == CLASE_CRITICA).astype(int)
    p = precision_score(y_t, y_p, zero_division=0)
    r = recall_score(y_t, y_p, zero_division=0)
    if p == 0 and r == 0:
        return 0.0
    beta2 = 4.0  # beta = 2 -> beta^2 = 4
    return float((1 + beta2) * (p * r) / (beta2 * p + r))


def evaluar_conjunto(nombre: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calcula métricas globales y específicas de Riesgo Alto (clase 2)."""
    y_t_crit = (y_true == CLASE_CRITICA).astype(int)
    y_p_crit = (y_pred == CLASE_CRITICA).astype(int)

    return {
        "modelo": nombre,
        "recall_riesgo_alto": float(recall_score(y_t_crit, y_p_crit, zero_division=0)),
        "precision_riesgo_alto": float(precision_score(y_t_crit, y_p_crit, zero_division=0)),
        "f1_riesgo_alto": float(f1_score(y_t_crit, y_p_crit, zero_division=0)),
        "f2_riesgo_alto": f2_score_clase_critica(y_true, y_pred),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main(ruta_csv: str = "datos/datos_huancayo.csv", semilla: int = 42) -> None:
    ruta_modelos = Path("modelos")
    ruta_graficas = Path("docs/graficas")
    ruta_modelos.mkdir(parents=True, exist_ok=True)
    ruta_graficas.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ruta_csv)
    X = df[FEATURES].to_numpy()
    y = df[TARGET].to_numpy()

    # 1. Partición estratificada SIN fuga de información: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=semilla
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=semilla
    )

    # 2. Ajuste del escalador ÚNICAMENTE sobre X_train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # 3. Modelos: Línea base trivial, Línea base simple y Red Neuronal (MLPClassifier)
    modelos = {
        "Base Trivial (Dummy)": DummyClassifier(strategy="most_frequent", random_state=semilla),
        "Base Simple (LogReg)": LogisticRegression(max_iter=1000, random_state=semilla),
        "Red Neuronal (MLP 64-32)": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=1e-3,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=400,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=semilla,
        ),
    }

    resultados_val = []
    for nombre, clf in modelos.items():
        clf.fit(X_train_scaled, y_train)
        pred_val = clf.predict(X_val_scaled)
        resultados_val.append(evaluar_conjunto(nombre, y_val, pred_val))

    df_val = pd.DataFrame(resultados_val)
    print("\n--- Resultados en Validación ---")
    print(df_val.to_string(index=False))

    # Evaluación final en Test (una sola vez al cierre de selección)
    mlp = modelos["Red Neuronal (MLP 64-32)"]
    pred_test = mlp.predict(X_test_scaled)
    metricas_test = evaluar_conjunto(
        "Red Neuronal (MLP 64-32) [TEST]", y_test, pred_test)
    print("\n--- Evaluación Final en Test (MLP) ---")
    print(metricas_test)

    # 4. Gráfica 1: Matriz de confusión en Test
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["0: Bajo", "1: Moderado", "2: Alto"],
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de Confusión (Test) - Riesgo Papa Huancayo")
    plt.tight_layout()
    plt.savefig(ruta_graficas / "matriz_confusion.png", dpi=150)
    plt.close()

    # 5. Gráfica 2: Métricas de Riesgo Alto (Clase 2) en Test
    nombres_m = ["Recall", "Precision", "F1-Score", "F2-Score"]
    valores_m = [
        metricas_test["recall_riesgo_alto"],
        metricas_test["precision_riesgo_alto"],
        metricas_test["f1_riesgo_alto"],
        metricas_test["f2_riesgo_alto"],
    ]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(nombres_m, valores_m)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Puntaje")
    ax.set_title("Métricas en Clase Crítica: Riesgo Alto (Clase 2)")
    for bar, val in zip(bars, valores_m):
        ax.text(bar.get_x() + bar.get_width() / 2, val +
                0.02, f"{val:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(ruta_graficas / "metricas_clase_riesgo_alto.png", dpi=150)
    plt.close()

    # 6. Gráfica 3: Comparativa contra líneas base en Validación
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x_idx = np.arange(len(df_val))
    ancho = 0.35
    ax.bar(x_idx - ancho / 2,
           df_val["recall_riesgo_alto"], width=ancho, label="Recall (Clase 2)")
    ax.bar(x_idx + ancho / 2, df_val["f2_riesgo_alto"],
           width=ancho, label="F2-Score (Clase 2)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(df_val["modelo"], rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Puntaje")
    ax.set_title("Comparativa vs. Líneas Base (Validación)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ruta_graficas / "comparativa_lineas_base.png", dpi=150)
    plt.close()

    # 7. Guardar modelo, escalador y ficha técnica
    joblib.dump(mlp, ruta_modelos / "modelo_mlp_papa.joblib")
    joblib.dump(scaler, ruta_modelos / "scaler_papa.joblib")

    ficha = {
        "version_modelo": "mlp_papa_v1",
        "arquitectura": "MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu')",
        "cultivo": "Papa (Solanum tuberosum)",
        "region": "Huancayo / Valle del Mantaro",
        "origen_datos": "Sintético en Python (datos/datos_huancayo.csv, n=2500)",
        "particion": {"train": 0.70, "val": 0.15, "test": 0.15, "estrategia": "estratificada_sin_fuga"},
        "metrica_prioritaria": "Recall y F2-Score en clase 2 (Riesgo Alto) por costo de falso negativo",
        "metricas_validacion": resultados_val,
        "metricas_prueba": metricas_test,
        "graficas_generadas": [
            str(ruta_graficas / "matriz_confusion.png"),
            str(ruta_graficas / "metricas_clase_riesgo_alto.png"),
            str(ruta_graficas / "comparativa_lineas_base.png"),
        ],
    }
    with open(ruta_modelos / "ficha_modelo_papa.json", "w", encoding="utf-8") as f:
        json.dump(ficha, f, indent=2, ensure_ascii=False)

    print("Artefactos, ficha y gráficas guardados correctamente.")


if __name__ == "__main__":
    main()
