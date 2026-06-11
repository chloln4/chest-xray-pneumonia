"""
utils.py — Funciones auxiliares para el proyecto de clasificación de neumonía
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_curve, auc)
import seaborn as sns


def plot_class_distribution(train_dir, val_dir, test_dir):
    """Visualiza la distribución de clases en los 3 splits."""
    import os
    splits = {'Train': train_dir, 'Validation': val_dir, 'Test': test_dir}
    classes = ['NORMAL', 'PNEUMONIA']
    data = {split: [len(os.listdir(os.path.join(path, c))) for c in classes]
            for split, path in splits.items()}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    colors = ['#378ADD', '#E24B4A']
    for ax, (split, counts) in zip(axes, data.items()):
        bars = ax.bar(classes, counts, color=colors)
        ax.set_title(split)
        ax.set_ylabel('Cantidad de imágenes')
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                    str(count), ha='center', fontsize=11)
    plt.suptitle('Distribución de clases por split', fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_sample_images(generator, n=6):
    """Muestra n imágenes de muestra con sus etiquetas."""
    images, labels = next(generator)
    class_names = list(generator.class_indices.keys())
    fig, axes = plt.subplots(2, n // 2, figsize=(14, 6))
    for i, ax in enumerate(axes.flat):
        img = images[i]
        img = (img - img.min()) / (img.max() - img.min())
        ax.imshow(img if img.shape[-1] == 3 else img[:, :, 0], cmap='gray')
        ax.set_title(class_names[int(labels[i])], fontsize=11)
        ax.axis('off')
    plt.suptitle('Ejemplos del dataset', fontsize=13)
    plt.tight_layout()
    plt.show()


def plot_training_history(history):
    """Grafica las curvas de loss y accuracy del entrenamiento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

    ax1.plot(history.history['loss'], label='Train', color='#378ADD')
    ax1.plot(history.history['val_loss'], label='Validation', color='#E24B4A')
    ax1.set_title('Loss por época')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Loss')
    ax1.legend()

    ax2.plot(history.history['accuracy'], label='Train', color='#378ADD')
    ax2.plot(history.history['val_accuracy'], label='Validation', color='#E24B4A')
    ax2.set_title('Accuracy por época')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Visualiza la matriz de confusión."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.ylabel('Etiqueta real')
    plt.xlabel('Etiqueta predicha')
    plt.title('Matriz de confusión')
    plt.tight_layout()
    plt.show()
    print("\nReporte de clasificación:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))


def plot_roc_curve(y_true, y_scores):
    """Grafica la curva ROC con el valor AUC."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#185FA5', lw=2,
             label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('Tasa de falsos positivos')
    plt.ylabel('Tasa de verdaderos positivos (Recall)')
    plt.title('Curva ROC')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()
    return roc_auc


def predict_single_image(model, img_path, target_size=(224, 224)):
    """Predice la clase de una imagen externa y muestra el resultado."""
    from tensorflow.keras.preprocessing import image
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prob = model.predict(img_array)[0][0]
    clase = 'PNEUMONIA' if prob > 0.5 else 'NORMAL'
    confianza = prob if prob > 0.5 else 1 - prob

    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f'Predicción: {clase}\nConfianza: {confianza:.1%}', fontsize=12)
    plt.tight_layout()
    plt.show()
    return clase, float(confianza)
