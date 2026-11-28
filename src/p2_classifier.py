# P2 - Parte 2: clasificador binario con regresión logística
#
# Vamos a clasificar mensajes de foros por tema con una regresión logística
# implementada desde cero, que usa características basadas en las embeddings
# skip-gram de la parte 1.
#
# Los datos son mensajes de dos grupos de 20 Newsgroups, el mismo origen que el corpus
# de las embeddings: `sci.crypt` (criptografía), que será la clase 1, y
# `sci.electronics` (electrónica), la clase 0. Están en `data/binary_train.tsv`
# (entrenamiento, 350 por grupo) y `data/binary_test.tsv` (evaluación, 200 por
# grupo): una línea por ejemplo, con el texto y la etiqueta (el nombre del grupo)
# separados por un tabulador.
#
# Como dependencias externas, solo se podrá usar NumPy.
#
# Peso de esta parte de la práctica en la nota: 2/10.

import numpy as np
import pickle

from p1_bpe import ByteLevelBPE


def sigmoid(x):
    """Sigmoide estable para arrays de cualquier signo."""
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[neg])
    out[neg] = ez / (1.0 + ez)
    return out


def load_embeddings(fpath):
    """Carga embeddings desde un fichero de texto en formato word2vec.

    La primera línea contiene vocab_size y embedding_dim. Las siguientes líneas
    corresponden en orden a los ids 0..vocab_size-1; usamos rsplit para separar
    el token textual (que puede contener espacios) de los valores numéricos.
    """
    with open(fpath, "r", encoding="utf-8") as f:
        header = f.readline().split()
        vocab_size = int(header[0])
        embedding_dim = int(header[1])

        E = np.zeros((vocab_size, embedding_dim), dtype=np.float32)
        for token_id, line in enumerate(f):
            parts = line.rstrip("\r\n").rsplit(" ", embedding_dim)
            E[token_id] = np.array(parts[1:], dtype=np.float32)

    return E


def load_tokenizer(model_path):
    """Carga el tokenizador BPE guardado con pickle."""
    with open(model_path, "rb") as f:
        return pickle.load(f)


def get_text_embedding(text, bpe, E, normalize=False):
    """Devuelve una embedding agregada de los tokens del texto.

    Tokeniza con el BPE y promedia las embeddings de los tokens. Opcionalmente
    normaliza el vector resultante a norma L2 unitaria.
    """
    token_ids = bpe.encode(text)
    if not token_ids:
        return np.zeros(E.shape[1], dtype=np.float32)

    emb = E[token_ids].mean(axis=0)
    if normalize:
        norm = np.linalg.norm(emb)
        if norm > 0.0:
            emb = emb / norm

    return emb.astype(np.float32)


def load_dataset(fpath, bpe, E, normalize=False):
    """Carga un fichero TSV y devuelve matriz de características y etiquetas."""
    texts = []
    labels = []
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            text, label = line.split("\t")
            texts.append(text)
            labels.append(1 if label == "sci.crypt" else 0)

    X = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
    for i, text in enumerate(texts):
        X[i] = get_text_embedding(text, bpe, E, normalize=normalize)

    y = np.array(labels, dtype=np.float32)
    return X, y


def standardize_features(X_train, X_test):
    """Estandariza las características restando la media y dividiendo por std.

    Los parámetros se calculan únicamente sobre el conjunto de entrenamiento
    para evitar fugas de información hacia el conjunto de evaluación.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    # Evitamos división por cero en dimensiones constantes.
    std[std == 0.0] = 1.0
    X_train_std = (X_train - mean) / std
    X_test_std = (X_test - mean) / std
    return X_train_std, X_test_std


class LogisticRegression:
    """Regresión logística binaria con descenso de gradiente por lotes."""

    def __init__(self, input_dim, lr=0.1, rng=None):
        self.lr = lr
        self.rng = rng if rng is not None else np.random.default_rng()
        # Inicialización pequeña de pesos y sesgo.
        self.w = self.rng.normal(0.0, 0.01, input_dim).astype(np.float32)
        self.b = np.float32(0.0)

    def forward(self, X):
        """Combinación lineal seguida de sigmoide."""
        z = X @ self.w + self.b
        return sigmoid(z)

    def backward(self, X, y_hat, y_true):
        """Calcula gradientes y actualiza pesos y sesgo."""
        error = y_hat - y_true
        # Gradiente respecto a los pesos: X^T * error / n.
        grad_w = (X.T @ error) / X.shape[0]
        grad_b = error.mean()
        self.w -= self.lr * grad_w
        self.b -= self.lr * grad_b

    def compute_loss(self, y_hat, y_true):
        """Entropía cruzada binaria media con recorte para evitar log(0)."""
        eps = 1e-12
        y_hat = np.clip(y_hat, eps, 1.0 - eps)
        return -np.mean(y_true * np.log(y_hat) + (1.0 - y_true) * np.log(1.0 - y_hat))

    def fit(self, X, y, epochs=1000):
        """Entrena el modelo mediante descenso de gradiente sobre todo el lote."""
        for epoch in range(epochs):
            y_hat = self.forward(X)
            loss = self.compute_loss(y_hat, y)
            self.backward(X, y_hat, y)

            if (epoch + 1) % 100 == 0 or epoch == 0:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {loss:.6f}")

    def predict(self, X):
        """Devuelve etiquetas binarias {0, 1}."""
        probs = self.forward(X)
        return (probs >= 0.5).astype(np.int32)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def main():
    bpe = load_tokenizer("modelov1.plk")
    E = load_embeddings("data/embeddings.txt")

    # Normalización L2 de las embeddings agregadas para estabilizar el
    # entrenamiento de la regresión logística.
    X_train, y_train = load_dataset("data/binary_train.tsv", bpe, E, normalize=True)
    X_test, y_test = load_dataset("data/binary_test.tsv", bpe, E, normalize=True)

    # Estandarización con media y std calculadas solo sobre entrenamiento.
    X_train, X_test = standardize_features(X_train, X_test)

    print(f"Train: {X_train.shape[0]} ejemplos, Test: {X_test.shape[0]} ejemplos")
    print(f"Dimensiones de las características: {X_train.shape[1]}")

    model = LogisticRegression(input_dim=X_train.shape[1], lr=0.5, rng=np.random.default_rng(42))
    model.fit(X_train, y_train, epochs=1000)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    print(f"Accuracy train: {accuracy(y_train, y_train_pred):.4f}")
    print(f"Accuracy test:  {accuracy(y_test, y_test_pred):.4f}")


if __name__ == "__main__":
    main()
