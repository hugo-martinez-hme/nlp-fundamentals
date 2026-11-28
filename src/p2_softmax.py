# P2 - Parte 3: clasificador con regresión logística multinomial (softmax)
#
# Vamos a clasificar mensajes de foros por tema con una regresión logística multinomial
# implementada desde cero, que usa características basadas, igual que en la parte 2, en
# las embeddings skip-gram de la parte 1.
#
# Los datos son, como en la parte 2, mensajes de 20 Newsgroups, ahora de seis grupos
# distintos de los de entonces. Están en `data/topics_train.tsv` (entrenamiento, 350
# por grupo) y `data/topics_test.tsv` (evaluación, 200 por grupo), con el mismo
# formato.
#
# Como dependencias externas, solo se podrán usar NumPy y las necesarias para las
# visualizaciones del TODO 3.
#
# Peso de esta parte de la práctica en la nota: 2/10.

import numpy as np
import matplotlib

matplotlib.use("Agg")  # Modo no interactivo para guardar figuras sin bloquear.
import matplotlib.pyplot as plt

from p1_bpe import ByteLevelBPE
from p2_classifier import (
    load_embeddings,
    load_tokenizer,
    get_text_embedding,
    standardize_features,
)


def load_topics_dataset(fpath, bpe, E, class_names, normalize=False):
    """Carga un fichero de topics y devuelve X, y y los nombres de las clases.

    Las etiquetas de texto se convierten a índices 0..K-1 según el orden de
    class_names.
    """
    label_to_idx = {name: i for i, name in enumerate(class_names)}
    texts = []
    labels = []

    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            text, label = line.split("\t")
            texts.append(text)
            labels.append(label_to_idx[label])

    X = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
    for i, text in enumerate(texts):
        X[i] = get_text_embedding(text, bpe, E, normalize=normalize)

    y = np.array(labels, dtype=np.int32)
    return X, y


class SoftmaxRegression:
    """Regresión logística multinomial con softmax y entropía cruzada."""

    def __init__(self, input_dim, n_classes, lr=0.1, rng=None):
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.lr = lr
        self.rng = rng if rng is not None else np.random.default_rng()
        # W: (input_dim, n_classes), una columna por clase.
        self.W = self.rng.normal(0.0, 0.01, (input_dim, n_classes)).astype(np.float32)
        self.b = np.zeros(n_classes, dtype=np.float32)

    def forward(self, X):
        """Scores lineales seguidos de softmax estable por filas."""
        scores = X @ self.W + self.b
        # Restamos el máximo por fila para evitar desbordamiento en exp.
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        return probs

    def backward(self, X, y_hat, y_true):
        """Gradiente de la entropía cruzada respecto a W y b, y actualización."""
        # y_true_one_hot: (n_samples, n_classes)
        y_true_one_hot = np.zeros_like(y_hat)
        y_true_one_hot[np.arange(len(y_true)), y_true] = 1.0

        error = y_hat - y_true_one_hot  # (n_samples, n_classes)
        grad_W = (X.T @ error) / X.shape[0]
        grad_b = error.mean(axis=0)

        self.W -= self.lr * grad_W
        self.b -= self.lr * grad_b

    def compute_loss(self, y_hat, y_true):
        """Entropía cruzada multicategoría media con recorte numérico."""
        eps = 1e-12
        y_hat = np.clip(y_hat, eps, 1.0 - eps)
        correct_probs = y_hat[np.arange(len(y_true)), y_true]
        return -np.mean(np.log(correct_probs))

    def fit(self, X, y, epochs=1000):
        """Entrena el modelo mediante descenso de gradiente en lotes."""
        for epoch in range(epochs):
            y_hat = self.forward(X)
            loss = self.compute_loss(y_hat, y)
            self.backward(X, y_hat, y)

            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {loss:.6f}")

    def predict(self, X):
        """Devuelve la clase más probable para cada ejemplo."""
        probs = self.forward(X)
        return np.argmax(probs, axis=-1)


def confusion_matrix(y_true, y_pred, n_classes):
    """Matriz de confusión K x K desde cero."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for yt, yp in zip(y_true, y_pred):
        cm[yt, yp] += 1
    return cm


def compute_metrics(cm):
    """Calcula precision, recall y f1 por clase, y accuracy, macro y micro F1."""
    n_classes = cm.shape[0]
    precision = np.zeros(n_classes, dtype=np.float32)
    recall = np.zeros(n_classes, dtype=np.float32)
    f1 = np.zeros(n_classes, dtype=np.float32)

    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision[c] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision[c] + recall[c] > 0.0:
            f1[c] = 2.0 * precision[c] * recall[c] / (precision[c] + recall[c])
        else:
            f1[c] = 0.0

    accuracy = np.trace(cm) / cm.sum()
    f1_macro = f1.mean()

    # F1 micro = F1 calculado sobre los totales de TP, FP y FN.
    tp_total = np.trace(cm)
    fp_total = cm.sum() - tp_total
    fn_total = cm.sum() - tp_total
    f1_micro = 2.0 * tp_total / (2.0 * tp_total + fp_total + fn_total)

    return precision, recall, f1, accuracy, f1_macro, f1_micro


def plot_confusion_matrix(cm, class_names, fpath="confusion_matrix_softmax.png"):
    """Guarda una figura de la matriz de confusión usando matplotlib."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title("Matriz de confusión - SoftmaxRegression")

    # Añadimos los valores en cada celda.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            text = ax.text(j, i, cm[i, j], ha="center", va="center", color="black")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close(fig)
    print(f"Figura guardada en {fpath}")


def main():
    bpe = load_tokenizer("modelov1.plk")
    E = load_embeddings("data/embeddings.txt")

    class_names = [
        "comp.graphics",
        "rec.autos",
        "rec.motorcycles",
        "sci.med",
        "sci.space",
        "talk.politics.mideast",
    ]

    X_train, y_train = load_topics_dataset(
        "data/topics_train.tsv", bpe, E, class_names, normalize=True
    )
    X_test, y_test = load_topics_dataset(
        "data/topics_test.tsv", bpe, E, class_names, normalize=True
    )

    # Estandarización con media y std calculadas solo sobre entrenamiento.
    X_train, X_test = standardize_features(X_train, X_test)

    print(f"Train: {X_train.shape[0]} ejemplos, Test: {X_test.shape[0]} ejemplos")
    print(f"Dimensiones: {X_train.shape[1]}, Clases: {len(class_names)}")

    model = SoftmaxRegression(
        input_dim=X_train.shape[1],
        n_classes=len(class_names),
        lr=0.5,
        rng=np.random.default_rng(42),
    )
    model.fit(X_train, y_train, epochs=1000)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_test_pred, len(class_names))
    precision, recall, f1, acc, f1_macro, f1_micro = compute_metrics(cm)

    print("\n=== Matriz de confusión (filas: real, columnas: predicción) ===")
    # Encabezado.
    header = f"{'Real / Pred':<25}" + "".join(f"{name[:10]:>10}" for name in class_names)
    print(header)
    for i, name in enumerate(class_names):
        row = f"{name:<25}" + "".join(f"{cm[i, j]:>10}" for j in range(len(class_names)))
        print(row)

    print("\n=== Métricas por clase ===")
    print(f"{'Clase':<25} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for i, name in enumerate(class_names):
        print(f"{name:<25} {precision[i]:>10.4f} {recall[i]:>10.4f} {f1[i]:>10.4f}")

    print(f"\nAccuracy:  {acc:.4f}")
    print(f"F1 Macro:  {f1_macro:.4f}")
    print(f"F1 Micro:  {f1_micro:.4f}")

    plot_confusion_matrix(cm, class_names)


if __name__ == "__main__":
    main()
