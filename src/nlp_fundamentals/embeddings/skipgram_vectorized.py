# P2 - Parte 4: vectorización del skip-gram
#
# El entrenamiento del skip-gram original hace muy pocas cuentas por par (un puñado de
# productos escalares de baja dimensionalidad), pero tarda demasiado.
#
# Escribe una segunda implementación del entrenamiento del modelo skip-gram que saque
# el trabajo de los bucles de Python y lo haga con operaciones de NumPy sobre muchos
# pares a la vez. Tendrás que decidir cómo generar los pares de una época con la
# ventana dinámica, cómo obtener las muestras negativas sin una llamada por par, y qué
# pasa cuando un mismo token aparece varias veces en un lote de pares que se actualizan
# a la vez. La carga, el submuestreo y la distribución del muestreo negativo no
# cambian.
#
# Aquí, a diferencia de la P1, el resultado no puede ser idéntico al de la versión de
# bucles. Lo que tiene que mantenerse es la calidad. Compruébala de forma intrínseca
# con la pérdida media por par de cada época y de forma extrínseca con la exactitud de
# los clasificadores entrenados con las embeddings de cada versión.
#
# Mide el tiempo de entrenamiento de las dos versiones y comprueba la influencia del
# tamaño del lote, tanto en tiempo como en calidad.
#
# Como dependencias externas, solo se podrá usar NumPy para la implementación del
# modelo.
#
# Peso de esta parte de la práctica en la nota: 2/10.

import numpy as np
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Reutilizamos la versión de bucles y las funciones de carga y evaluación.
from nlp_fundamentals.embeddings.skipgram import sigmoid, Trainer as LoopTrainer
from nlp_fundamentals.classification.logistic import (
    LogisticRegression,
    accuracy as bin_accuracy,
    standardize_features,
)
from nlp_fundamentals.classification.softmax import (
    SoftmaxRegression,
    confusion_matrix,
    compute_metrics,
)


CLASS_NAMES = [
    "comp.graphics",
    "rec.autos",
    "rec.motorcycles",
    "sci.med",
    "sci.space",
    "talk.politics.mideast",
]


class VectorizedTrainer(LoopTrainer):
    """Skip-gram con muestreo negativo entrenado por lotes de NumPy.

    Hereda de `Trainer` para reutilizar la carga del corpus, el submuestreo y
    la distribución de muestreo negativo.
    """

    def __init__(
        self,
        corpus_fpath,
        rng,
        embedding_dim,
        window_size,
        epochs,
        lr,
        lr_min_factor,
        neg_samples,
        batch_size=1024,
        cache_fpath=None,
    ):
        super().__init__(
            corpus_fpath=corpus_fpath,
            rng=rng,
            embedding_dim=embedding_dim,
            window_size=window_size,
            epochs=epochs,
            lr=lr,
            lr_min_factor=lr_min_factor,
            neg_samples=neg_samples,
            cache_fpath=cache_fpath,
        )
        self.batch_size = batch_size

        # Buffer circular de muestras negativas, mucho mayor que un lote, para
        # evitar llamadas repetidas a rng.choice durante el entrenamiento.
        self._neg_buffer_size = max(1048576, batch_size * neg_samples * 10)
        self._neg_buffer = self.rng.choice(
            self.vocab_size, size=self._neg_buffer_size, p=self.neg_prob
        ).astype(np.int32)
        self._neg_ptr = 0

    def _generate_pairs_epoch(self):
        """Genera todos los pares (central, contexto) de una época en dos arrays.

        Aplica ventana dinámica en [1, window_size] y no cruza límites de
        documento. El corpus se aplana en un único array; para cada desplazamiento
        posible se usan máscaras booleanas sobre NumPy, sin bucles por documento.
        """
        all_tokens = np.concatenate(
            [np.array(doc, dtype=np.int32) for doc in self.corpus]
        )
        doc_ids = np.concatenate(
            [
                np.full(len(doc), i, dtype=np.int32)
                for i, doc in enumerate(self.corpus)
            ]
        )

        # Ventana dinámica sorteada una sola vez para cada posición.
        w = self.rng.integers(1, self.window_size + 1, size=len(all_tokens)).astype(
            np.int32
        )

        centers_list = []
        contexts_list = []
        for d in range(1, self.window_size + 1):
            # Solo se consideran pares dentro del mismo documento.
            same_doc = doc_ids[:-d] == doc_ids[d:]

            # Dirección 1: center = i, context = i + d.
            mask1 = same_doc & (d <= w[:-d])
            centers_list.append(all_tokens[:-d][mask1])
            contexts_list.append(all_tokens[d:][mask1])

            # Dirección 2: center = i + d, context = i.
            mask2 = same_doc & (d <= w[d:])
            centers_list.append(all_tokens[d:][mask2])
            contexts_list.append(all_tokens[:-d][mask2])

        centers = np.concatenate(centers_list)
        contexts = np.concatenate(contexts_list)
        perm = self.rng.permutation(len(centers))
        return centers[perm], contexts[perm]

    def _sample_neg_batch(self, centers_batch, contexts_batch):
        """Muestrea negativas para un lote entero usando un buffer pre-calculado.

        Re-muestrea únicamente las posiciones que coincidan con el token central
        o de contexto de su fila.
        """
        B = centers_batch.shape[0]
        total_needed = B * self.neg_samples

        # Tomamos del buffer circular tantos tokens como necesitemos.
        negs = np.zeros(total_needed, dtype=np.int32)
        filled = 0
        while filled < total_needed:
            available = len(self._neg_buffer) - self._neg_ptr
            take = min(available, total_needed - filled)
            negs[filled : filled + take] = self._neg_buffer[
                self._neg_ptr : self._neg_ptr + take
            ]
            self._neg_ptr += take
            filled += take
            if self._neg_ptr >= len(self._neg_buffer):
                self._neg_buffer = self.rng.choice(
                    self.vocab_size, size=self._neg_buffer_size, p=self.neg_prob
                ).astype(np.int32)
                self._neg_ptr = 0

        negs = negs.reshape(B, self.neg_samples)

        # Re-muestreo rápido de colisiones mediante máscara booleana.
        forbidden = (negs == centers_batch[:, None]) | (
            negs == contexts_batch[:, None]
        )
        while np.any(forbidden):
            n_resample = int(forbidden.sum())
            new_samples = self.rng.choice(
                self.vocab_size, size=n_resample, p=self.neg_prob
            ).astype(np.int32)
            negs[forbidden] = new_samples
            forbidden = (negs == centers_batch[:, None]) | (
                negs == contexts_batch[:, None]
            )

        return negs

    def train(self):
        init_range = 0.5 / self.embedding_dim
        T = self.rng.uniform(
            -init_range, init_range, (self.vocab_size, self.embedding_dim)
        ).astype(np.float32)
        C = self.rng.uniform(
            -init_range, init_range, (self.vocab_size, self.embedding_dim)
        ).astype(np.float32)

        lr_min = self.lr * self.lr_min_factor
        total_tokens = sum(len(doc) for doc in self.corpus)
        total_steps = max(total_tokens * self.epochs, 1)
        token_step = 0.0

        for epoch in range(self.epochs):
            start_time = time.time()
            centers, contexts = self._generate_pairs_epoch()
            n_pairs = centers.shape[0]
            n_batches = (n_pairs + self.batch_size - 1) // self.batch_size

            # Número medio de pares por token central en esta época.
            pairs_per_center = n_pairs / total_tokens if total_tokens > 0 else 1.0

            epoch_loss = 0.0

            for b in range(n_batches):
                b_start = b * self.batch_size
                b_end = min(b_start + self.batch_size, n_pairs)
                bc = centers[b_start:b_end]
                bctx = contexts[b_start:b_end]
                B = bc.shape[0]

                progress = token_step / total_steps
                current_lr = self.lr - progress * (self.lr - lr_min)
                if current_lr < lr_min:
                    current_lr = lr_min

                # Embeddings originales del lote.
                t_orig = T[bc].copy()
                c_orig = C[bctx].copy()

                # Muestras positivas.
                pos_scores = sigmoid(np.sum(t_orig * c_orig, axis=1))

                # Muestras negativas.
                negs = self._sample_neg_batch(bc, bctx)
                n_orig = C[negs].copy()
                neg_scores = sigmoid(np.einsum("bd,bkd->bk", t_orig, n_orig))

                # Gradientes.
                grad_pos = current_lr * (1.0 - pos_scores)
                grad_neg = current_lr * (-neg_scores)

                # Acumulación con np.add.at para índices repetidos.
                np.add.at(T, bc, grad_pos[:, None] * c_orig)
                np.add.at(T, bc, (grad_neg[:, :, None] * n_orig).sum(axis=1))
                np.add.at(C, bctx, grad_pos[:, None] * t_orig)
                np.add.at(C, negs, grad_neg[:, :, None] * t_orig[:, None, :])

                epoch_loss += -np.log(pos_scores + 1e-10).sum()
                epoch_loss += -np.log(1.0 - neg_scores + 1e-10).sum()

                token_step += B / pairs_per_center

            elapsed = time.time() - start_time
            avg_loss = epoch_loss / n_pairs if n_pairs > 0 else 0.0
            print(
                f"Epoch {epoch + 1}/{self.epochs} - loss: {avg_loss:.6f} - "
                f"pairs: {n_pairs} - lr: {current_lr:.6f} - time: {elapsed:.2f}s"
            )

        return T, C


def tokenize_dataset(fpath, bpe):
    """Lee un TSV y devuelve una lista de listas de token ids por documento."""
    token_ids = []
    labels = []
    with open(fpath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            text, label = line.split("\t")
            token_ids.append(bpe.encode(text))
            labels.append(label)
    return token_ids, labels


def features_from_token_ids(token_ids, E, normalize=False):
    """Construye la matriz de características promediando embeddings por documento."""
    X = np.zeros((len(token_ids), E.shape[1]), dtype=np.float32)
    for i, ids in enumerate(token_ids):
        if ids:
            emb = E[ids].mean(axis=0)
            if normalize:
                norm = np.linalg.norm(emb)
                if norm > 0.0:
                    emb = emb / norm
            X[i] = emb
    return X


def pretokenize_eval_datasets(bpe):
    """Lee y tokeniza una sola vez los 4 TSV de evaluación.

    Devuelve un diccionario con las listas de token ids y los arrays de
    etiquetas, para que `prepare_all_features` solo tenga que promediar las
    embeddings de cada modelo entrenado.
    """
    bin_train_ids, bin_train_labels = tokenize_dataset("data/binary_train.tsv", bpe)
    bin_test_ids, bin_test_labels = tokenize_dataset("data/binary_test.tsv", bpe)
    sm_train_ids, sm_train_labels = tokenize_dataset("data/topics_train.tsv", bpe)
    sm_test_ids, sm_test_labels = tokenize_dataset("data/topics_test.tsv", bpe)

    # Etiquetas binarias: sci.crypt = 1, sci.electronics = 0.
    y_bin_train = np.array(
        [1 if lbl == "sci.crypt" else 0 for lbl in bin_train_labels], dtype=np.float32
    )
    y_bin_test = np.array(
        [1 if lbl == "sci.crypt" else 0 for lbl in bin_test_labels], dtype=np.float32
    )

    # Etiquetas multinomiales.
    label_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    y_sm_train = np.array(
        [label_to_idx[lbl] for lbl in sm_train_labels], dtype=np.int32
    )
    y_sm_test = np.array(
        [label_to_idx[lbl] for lbl in sm_test_labels], dtype=np.int32
    )

    return {
        "bin_train_ids": bin_train_ids,
        "bin_test_ids": bin_test_ids,
        "y_bin_train": y_bin_train,
        "y_bin_test": y_bin_test,
        "sm_train_ids": sm_train_ids,
        "sm_test_ids": sm_test_ids,
        "y_sm_train": y_sm_train,
        "y_sm_test": y_sm_test,
    }


def prepare_all_features(eval_data, E, normalize=True):
    """Genera las características a partir de los token ids ya cacheados.

    Para cada conjunto se promedian las embeddings de sus tokens, se normalizan
    y se estandarizan usando siempre la media y desviación del entrenamiento.
    """
    X_bin_train = features_from_token_ids(
        eval_data["bin_train_ids"], E, normalize=normalize
    )
    X_bin_test = features_from_token_ids(
        eval_data["bin_test_ids"], E, normalize=normalize
    )
    X_bin_train, X_bin_test = standardize_features(X_bin_train, X_bin_test)

    X_sm_train = features_from_token_ids(
        eval_data["sm_train_ids"], E, normalize=normalize
    )
    X_sm_test = features_from_token_ids(
        eval_data["sm_test_ids"], E, normalize=normalize
    )
    X_sm_train, X_sm_test = standardize_features(X_sm_train, X_sm_test)

    return (
        X_bin_train,
        eval_data["y_bin_train"],
        X_bin_test,
        eval_data["y_bin_test"],
        X_sm_train,
        eval_data["y_sm_train"],
        X_sm_test,
        eval_data["y_sm_test"],
    )


def evaluate_binary(X_train, y_train, X_test, y_test, epochs=1000):
    """Entrena y evalúa la regresión logística binaria."""
    model = LogisticRegression(
        input_dim=X_train.shape[1], lr=0.5, rng=np.random.default_rng(42)
    )
    model.fit(X_train, y_train, epochs=epochs)
    y_test_pred = model.predict(X_test)
    return bin_accuracy(y_test, y_test_pred)


def evaluate_softmax(X_train, y_train, X_test, y_test, n_classes, epochs=1000):
    """Entrena y evalúa la regresión logística multinomial."""
    model = SoftmaxRegression(
        input_dim=X_train.shape[1],
        n_classes=n_classes,
        lr=0.5,
        rng=np.random.default_rng(42),
    )
    model.fit(X_train, y_train, epochs=epochs)
    y_test_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_test_pred, n_classes)
    _, _, _, acc, f1_macro, f1_micro = compute_metrics(cm)
    return acc, f1_macro, f1_micro


def train_original():
    """Entrena la versión de bucles y devuelve embeddings y tiempo."""
    print("\n=== Entrenando versión original (bucles) ===")
    trainer = LoopTrainer(
        corpus_fpath="data/corpus_full.txt",
        rng=np.random.default_rng(42),
        embedding_dim=100,
        window_size=5,
        epochs=5,
        lr=0.05,
        lr_min_factor=0.0001,
        neg_samples=5,
    )
    start = time.time()
    T, C = trainer.train()
    elapsed = time.time() - start
    E = (T + C) / 2.0
    return E, elapsed, trainer.bpe


def train_vectorized(batch_size):
    """Entrena la versión vectorizada con un tamaño de lote dado."""
    print(f"\n=== Entrenando versión vectorizada (batch_size={batch_size}) ===")
    trainer = VectorizedTrainer(
        corpus_fpath="data/corpus_full.txt",
        rng=np.random.default_rng(42),
        embedding_dim=100,
        window_size=5,
        epochs=5,
        lr=0.05,
        lr_min_factor=0.0001,
        neg_samples=5,
        batch_size=batch_size,
    )
    start = time.time()
    T, C = trainer.train()
    elapsed = time.time() - start
    E = (T + C) / 2.0
    return E, elapsed, trainer.bpe


def plot_vectorized_comparison(results, fpath="comparativa_vectorizado.png"):
    """Guarda una figura comparando tiempos y accuracies de las configuraciones."""
    labels = ["original"] + [f"bs={r['batch_size']}" for r in results[1:]]
    times = [r["time_s"] for r in results]
    acc_bin = [r["acc_bin"] for r in results]
    acc_sm = [r["acc_sm"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Tiempo de entrenamiento.
    axes[0].bar(labels, times, color="steelblue")
    axes[0].set_ylabel("Tiempo (s)")
    axes[0].set_title("Tiempo de entrenamiento")
    axes[0].tick_params(axis="x", rotation=45)

    # Accuracy en los dos clasificadores.
    x = np.arange(len(labels))
    width = 0.35
    axes[1].bar(x - width / 2, acc_bin, width, label="Binario", color="coral")
    axes[1].bar(x + width / 2, acc_sm, width, label="Softmax", color="seagreen")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy en test")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45)
    axes[1].legend()
    axes[1].set_ylim(0.0, 1.0)

    plt.tight_layout()
    plt.savefig(fpath)
    plt.close(fig)
    print(f"Figura comparativa guardada en {fpath}")


def main():
    # Entrenamos la versión original una sola vez.
    E_loop, t_loop, bpe = train_original()

    # Tokenizamos los cuatro conjuntos de evaluación una sola vez y reutilizamos
    # esos token ids para todos los modelos entrenados.
    print("\nTokenizando conjuntos de evaluación...")
    eval_data = pretokenize_eval_datasets(bpe)

    features_loop = prepare_all_features(eval_data, E_loop)
    acc_bin_loop = evaluate_binary(*features_loop[:4])
    acc_sm_loop, f1_macro_loop, f1_micro_loop = evaluate_softmax(
        *features_loop[4:], n_classes=6
    )

    results = []
    results.append({
        "version": "original (bucles)",
        "batch_size": "-",
        "time_s": t_loop,
        "acc_bin": acc_bin_loop,
        "acc_sm": acc_sm_loop,
        "f1_macro_sm": f1_macro_loop,
        "f1_micro_sm": f1_micro_loop,
    })

    # Entrenamos la versión vectorizada con distintos tamaños de lote.
    batch_sizes = [64, 256, 1024, 4096]
    for bs in batch_sizes:
        E_vec, t_vec, _ = train_vectorized(bs)
        features_vec = prepare_all_features(eval_data, E_vec)
        acc_bin_vec = evaluate_binary(*features_vec[:4])
        acc_sm_vec, f1_macro_vec, f1_micro_vec = evaluate_softmax(
            *features_vec[4:], n_classes=6
        )
        results.append({
            "version": "vectorizado",
            "batch_size": bs,
            "time_s": t_vec,
            "acc_bin": acc_bin_vec,
            "acc_sm": acc_sm_vec,
            "f1_macro_sm": f1_macro_vec,
            "f1_micro_sm": f1_micro_vec,
        })

    # Tabla comparativa.
    print("\n" + "=" * 90)
    print(
        f"{'Versión':<22} {'Batch':>8} {'Tiempo (s)':>12} "
        f"{'Acc Bin':>10} {'Acc SM':>10} {'F1 Macro':>10} {'F1 Micro':>10}"
    )
    print("=" * 90)
    for r in results:
        print(
            f"{r['version']:<22} {str(r['batch_size']):>8} {r['time_s']:>12.2f} "
            f"{r['acc_bin']:>10.4f} {r['acc_sm']:>10.4f} "
            f"{r['f1_macro_sm']:>10.4f} {r['f1_micro_sm']:>10.4f}"
        )
    print("=" * 90)

    plot_vectorized_comparison(results)


if __name__ == "__main__":
    main()


"""
ANÁLISIS DE RESULTADOS
======================

Ejecución realizada sobre `data/corpus_full.txt` (12 500 documentos,
~4.5 M de tokens tras el submuestreo) con los siguientes hiperparámetros:
  - embedding_dim = 100
  - window_size   = 5
  - epochs        = 5
  - lr            = 0.05
  - lr_min_factor = 0.0001
  - neg_samples   = 5

Tabla de resultados obtenida:

  Versión            Batch  Tiempo (s)  Acc Bin   Acc SM  F1 Macro  F1 Micro
  original (bucles)    -       188.46    0.7575   0.4942    0.4917    0.4942
  vectorizado          64        44.07    0.7500   0.5008    0.5005    0.5008
  vectorizado         256        41.75    0.7475   0.4975    0.4966    0.4975
  vectorizado        1024        37.91    0.7575   0.5083    0.5056    0.5083
  vectorizado        4096        42.71    0.7675   0.4967    0.4943    0.4967

Pérdida media por par en el skip-gram:
  - La versión de bucles no logra bajar la pérdida; de hecho aumenta ligeramente
    época a época (2.695 → 2.699 → 2.710 → 2.717 → 2.720). Con lr=0.05 y cinco
    negativos por positivo, el gradiente es muy ruidoso y el modelo rebota cerca
    de un mínimo sin estabilizarse.
  - La versión vectorizada reduce la pérdida en cada época para todos los
    tamaños de lote probados. Por ejemplo, con batch_size=64 baja de 2.694 a
    2.647; con batch_size=1024 de 2.699 a 2.648. Esta mejora se debe a dos
    factores combinados: (1) antes de cada época se barajan globalmente todos
    los pares (`rng.permutation`), rompiendo la fuerte correlación secuencial de
    actualizar documento a documento en orden, y (2) la actualización por
    mini-lotes promedia el ruido de las muestras negativas, lo que da pasos más
    estables.
  - Con batch_size=4096 la primera época parte de 2.900, probablemente porque
    actualizar muchos pares a la vez con el mismo learning rate genera un paso
    inicial más brusco; a partir de la segunda época la curva sigue la misma
    tendencia descendente.

Comparación intrínseca:
  - La vectorizada es claramente superior: su curva de pérdida desciende de
    forma consistente y el entrenamiento es entre 4 y 5 veces más rápido que el
    de bucles (~38 s/época frente a ~188 s en total).

Comparación extrínseca:
  - En el clasificador binario ambas versiones rondan el 75% de accuracy, sin
    diferencias significativas. La mejor puntuación la consigue batch_size=4096
    con 76.75%, aunque la original también alcanza el 75.75%.
  - En el clasificador softmax de 6 clases el modelo base obtiene un 49.42%,
    valor que triplica ampliamente el azar (16.7%) y logra que todas las clases
    tengan su máximo en la diagonal principal de la matriz de confusión. Es un
    resultado sólido si se tiene en cuenta que el tokenizador BPE tiene un
    vocabulario compacto de 500 tokens (subpalabras) y que cada documento se
    resume mediante la media simple de sus embeddings. La mejor puntuación la
    consigue batch_size=1024 con 50.83%.

Efecto del tamaño de lote:
  - En cuanto a velocidad, los lotes de 256 y 1024 son los más rápidos
    (~37-42 s frente a ~188 s de la versión de bucles). El lote 4096 no gana
    tiempo respecto a 1024 porque la generación de pares y el re-muestreo de
    negativas empiezan a dominar sobre el cómputo matricial.
  - En cuanto a calidad, no hay un ganador absoluto: batch_size=1024 obtiene el
    mejor accuracy en softmax (50.83%) mientras que batch_size=4096 lo hace en
    el binario (76.75%). En general, lotes moderados (256-1024) ofrecen el mejor
    compromiso entre velocidad y calidad.
"""
