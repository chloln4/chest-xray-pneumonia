# Detección de Neumonía con CNN y Transfer Learning

**Inteligencia Computacional — UNMDP 2024**  
Clasificación binaria de radiografías pulmonares: Normal vs Neumonía

---

## Objetivo

Construir un clasificador automático de imágenes médicas capaz de detectar neumonía a partir de radiografías pulmonares de pacientes pediátricos, utilizando una red neuronal convolucional con Transfer Learning (VGG16).

## Dataset

**Chest X-Ray Images (Pneumonia)** — [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Split      | Normal | Neumonía | Total  |
|------------|--------|----------|--------|
| Train      | 1341   | 3875     | 5216   |
| Validation | 8      | 8        | 16     |
| Test       | 234    | 390      | 624    |

- Formato: JPEG, escala de grises, tamaño variable (redimensionado a 224×224)
- Desbalance significativo: ~74% neumonía vs ~26% normal

## Estructura del proyecto

```
chest-xray-pneumonia/
├── notebooks/
│   ├── 01_exploracion_datos.ipynb       # Análisis del dataset, visualizaciones
│   ├── 02_entrenamiento_vgg16.ipynb     # Transfer Learning + fine-tuning
│   └── 03_evaluacion_resultados.ipynb   # Métricas, matriz de confusión, ROC
├── src/
│   └── utils.py                         # Funciones auxiliares reutilizables
├── requirements.txt
└── README.md
```

## Metodología

1. **Exploración** — análisis del desbalance, visualización de imágenes por clase
2. **Preprocesamiento** — redimensionado 224×224, normalización, data augmentation
3. **Feature extractor** — VGG16 congelado + nuevo clasificador fully connected
4. **Fine-tuning** — descongelar últimas capas convolucionales, learning rate reducido
5. **Evaluación** — matriz de confusión, F1, AUC-ROC, prueba con imagen externa

## Resultados

*(completar luego del entrenamiento)*

| Métrica    | Valor |
|------------|-------|
| Accuracy   | —     |
| F1 (Neumonía) | —  |
| AUC-ROC    | —     |
| Recall (Neumonía) | — |

## Cómo ejecutar

1. Abrir los notebooks en Google Colab (botón abajo)
2. Montar Google Drive y descargar el dataset desde Kaggle
3. Ejecutar los notebooks en orden: `01` → `02` → `03`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

## Tecnologías

- Python 3.10
- TensorFlow / Keras
- NumPy, Pandas, Matplotlib, Scikit-learn

## IA Disclaimer

Partes del código y estructura fueron generadas con asistencia de Claude (Anthropic).  
Los prompts utilizados, las decisiones de diseño y la verificación de los resultados fueron realizados por los autores.

---

*Universidad Nacional de Mar del Plata — Facultad de Ingeniería*
