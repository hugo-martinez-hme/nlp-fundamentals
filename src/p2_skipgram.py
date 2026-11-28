# P2 - Parte 1: embeddings skip-gram
#
# Cada línea del corpus (`data/corpus_full.txt`) es un documento.
#
# Vamos a implementar desde cero un modelo skip-gram con muestreo negativo
# (word2vec), entrenado sobre los tokens del BPE de la práctica anterior.
#
# Como dependencias externas, solo se podrá usar NumPy para la implementación del
# modelo.
#
# Peso de cada parte de la práctica en la nota:
# * Skip-gram (esta): 4/10
# * Clasificador binario: 2/10
# * Clasificador multinomial: 2/10
# * Vectorización del skip-gram: 2/10

import numpy as np
import os
import pickle
import time

from p1_bpe import ByteLevelBPE


def sigmoid(x):
    """Sigmoide con recorte para evitar desbordamiento en exp."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


class Trainer:
    def _neg_sampling_fix(self):
        # TODO 2: Inicializa `self.neg_prob`, que será usado como distribución de
        # probabilidad a la hora de hacer el muestreo negativo, de modo que contenga las
        # frecuencias absolutas de cada token del vocabulario elevadas a 3/4 y
        # normalizadas, de modo que las probabilidades resultantes sumen 1.
        counts = np.zeros(self.vocab_size, dtype=np.float64)
        for doc in self.corpus:
            for tok in doc:
                counts[tok] += 1.0

        # Muestreo negativo: frecuencias elevadas a 3/4 para suavizar el sesgo
        # hacia los tokens más comunes.
        counts = np.power(counts, 0.75)
        total = counts.sum()
        if total > 0.0:
            self.neg_prob = counts / total
        else:
            self.neg_prob = np.ones(self.vocab_size, dtype=np.float64) / self.vocab_size

        # Buffer circular de muestras negativas para evitar llamadas repetidas a
        # rng.choice en cada par, que ralentiza enormemente el bucle de Python.
        self._neg_buffer = np.empty(0, dtype=np.int32)
        self._neg_ptr = 0

    def _subsample_data(self):
        # TODO 3: Reduce la ocurrencia de los tokens más frecuentes usando la siguiente
        # fórmula:
        # `p_keep = (np.sqrt(t / f) + t / f) if f > 0 else 1.0`
        # donde `t = 1e-5` y `f` es la frecuencia relativa del token en todo el corpus.
        # Los documentos deben seguir separados tras el submuestreo.
        total = sum(len(doc) for doc in self.corpus)
        freq = np.zeros(self.vocab_size, dtype=np.float64)
        for doc in self.corpus:
            for tok in doc:
                freq[tok] += 1.0

        if total > 0:
            freq = freq / total

        t = 1e-5
        # Vectorizamos la fórmula del submuestreo; donde f == 0 se conserva p_keep = 1.
        p_keep = np.ones(self.vocab_size, dtype=np.float64)
        mask = freq > 0.0
        p_keep[mask] = np.sqrt(t / freq[mask]) + t / freq[mask]
        p_keep = np.clip(p_keep, 0.0, 1.0)

        new_corpus = []
        for doc in self.corpus:
            filtered = [tok for tok in doc if self.rng.random() < p_keep[tok]]
            # Descartamos documentos que queden con menos de 2 tokens, pues no
            # aportan pares de entrenamiento.
            if len(filtered) >= 2:
                new_corpus.append(filtered)

        self.corpus = new_corpus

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
        cache_fpath=None,
    ):
        self.corpus_fpath = corpus_fpath
        self.rng = rng
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.epochs = epochs
        self.lr = lr
        self.lr_min_factor = lr_min_factor
        self.neg_samples = neg_samples

        # TODO 1.1: Carga el corpus y tokenízalo usando el tokenizador BPE de la
        # práctica anterior. El corpus debería quedar codificado como una lista de
        # documentos (uno por línea), cada uno una secuencia de ids de tokens: las
        # ventanas de contexto no deben cruzar de un documento a otro.
        # Codifica documento a documento, igual que se entrenó el BPE. Tarda unos
        # minutos.
        # Si guardaste el modelo con `pickle` ejecutando `python p1_bpe.py train`,
        # pickle registró la clase como `__main__.ByteLevelBPE`. Al importar
        # ByteLevelBPE a nivel de módulo, pickle puede resolver esa referencia
        # cuando este script se ejecute como punto de entrada.
        with open("modelov1.plk", "rb") as f:
            self.bpe = pickle.load(f)

        self.vocab_size = len(self.bpe.id2bytes)
        self.id2bytes = self.bpe.id2bytes

        # Caché local del corpus tokenizado para evitar re-codificar los ~9 MB
        # cada vez que se ejecuta el script. Se almacena como array de objetos de
        # NumPy; cada elemento es una lista de ids de un documento.
        if cache_fpath is None:
            cache_fpath = corpus_fpath + ".ids.npy"
        self.cache_fpath = cache_fpath

        if os.path.exists(cache_fpath):
            self.corpus = np.load(cache_fpath, allow_pickle=True).tolist()
        else:
            with open(corpus_fpath, "r", encoding="utf-8", errors="replace") as f:
                lines = [line.rstrip("\r\n") for line in f]
            self.corpus = [self.bpe.encode(line) for line in lines]
            np.save(cache_fpath, np.array(self.corpus, dtype=object))

        # Aplica ajustes para evitar la sobreponderancia de tokens frecuentes
        self._neg_sampling_fix()
        self._subsample_data()

    def sample_neg(self, forbidden):
        # TODO 1.2: Obtén una muestra negativa de `self.neg_samples` tokens, evitando
        # seleccionar aquellos en `forbidden`, que serán el token central y el de
        # contexto del par actual. Además, no se repite ningún negativo dentro del
        # mismo par para obtener gradientes más limpios.
        forbidden = set(forbidden)
        sampled = []
        while len(sampled) < self.neg_samples:
            # Recarga el buffer cuando se agota.
            if self._neg_ptr >= len(self._neg_buffer):
                self._neg_buffer = self.rng.choice(
                    self.vocab_size,
                    size=65536,
                    p=self.neg_prob,
                ).astype(np.int32)
                self._neg_ptr = 0

            tok = int(self._neg_buffer[self._neg_ptr])
            self._neg_ptr += 1
            if tok not in forbidden:
                sampled.append(tok)
                forbidden.add(tok)

        return sampled

    def train(self):
        # TODO 1.3: Inicializa dos matrices de `self.vocab_size` x `self.embedding_dim`
        # para tokens centrales y contexto.
        # Inicialización uniforme en un rango pequeño para evitar gradientes
        # desproporcionados al principio del entrenamiento.
        init_range = 0.5 / self.embedding_dim
        T = self.rng.uniform(
            -init_range, init_range, (self.vocab_size, self.embedding_dim)
        ).astype(np.float32)
        C = self.rng.uniform(
            -init_range, init_range, (self.vocab_size, self.embedding_dim)
        ).astype(np.float32)

        # Cota inferior del learning rate durante el decaimiento lineal.
        lr_min = self.lr * self.lr_min_factor

        # El decaimiento lineal se mide por token central procesado, no por par.
        # Cada token central se visita una vez por época; así el LR desciende de
        # self.lr al inicio exactamente hasta lr_min al final de la última época,
        # independientemente del tamaño sorteado de la ventana de contexto.
        total_tokens = sum(len(doc) for doc in self.corpus)
        total_steps = max(total_tokens * self.epochs, 1)
        token_step = 0

        for epoch in range(self.epochs):
            start_time = time.time()
            epoch_loss = 0.0
            n_pairs = 0

            # TODO 1.4: Para cada `epoch` y para cada token en el corpus:
            for doc in self.corpus:
                L = len(doc)
                if L < 2:
                    continue

                for i, center in enumerate(doc):
                    # TODO 5: Haz que el LR disminuya progresivamente durante el entrenamiento
                    # (linear decay), paso a paso, sin bajar de `self.lr * self.lr_min_factor`.
                    progress = token_step / total_steps
                    current_lr = self.lr - progress * (self.lr - lr_min)
                    if current_lr < lr_min:
                        current_lr = lr_min

                    # TODO 4: Usa una ventana de contexto dinámica, con tamaños que varíen
                    # aleatoriamente dentro del rango de la ventana estática original.
                    w = self.rng.integers(1, self.window_size + 1)
                    left = max(0, i - w)
                    right = min(L, i + w + 1)

                    for j in range(left, right):
                        if j == i:
                            continue
                        context = doc[j]

                        # Copia de la embedding del token central solo para este
                        # par (center, context). Se congela antes de modificar
                        # cualquiera de las dos embeddings del par.
                        t_orig = T[center].copy()
                        c_orig = C[context].copy()

                        # Muestra positiva: producto escalar y sigmoide.
                        pos_score = sigmoid(np.dot(t_orig, c_orig))
                        grad_pos = current_lr * (1.0 - pos_score)
                        T[center] += grad_pos * c_orig
                        C[context] += grad_pos * t_orig

                        epoch_loss += -np.log(pos_score + 1e-10)
                        n_pairs += 1

                        # Muestras negativas: se actualiza C[neg] directamente
                        # usando la copia original t_orig de este par.
                        for neg in self.sample_neg((center, context)):
                            n_orig = C[neg].copy()
                            neg_score = sigmoid(np.dot(t_orig, n_orig))
                            grad_neg = current_lr * (-neg_score)
                            T[center] += grad_neg * n_orig
                            C[neg] += grad_neg * t_orig
                            epoch_loss += -np.log(1.0 - neg_score + 1e-10)

                    token_step += 1

            elapsed = time.time() - start_time
            avg_loss = epoch_loss / n_pairs if n_pairs > 0 else 0.0
            print(
                f"Epoch {epoch + 1}/{self.epochs} - loss: {avg_loss:.6f} - "
                f"pairs: {n_pairs} - lr: {current_lr:.6f} - time: {elapsed:.2f}s"
            )

        # TODO 1.5: Devuelve las dos matrices de embeddings.
        return T, C


def dump_embeddings(fpath, bpe, E):
    # TODO 1.6: Escribe las embeddings en un fichero de texto donde, en la primera fila,
    # aparezca el tamaño del vocabulario y el número de dimensiones de las embeddings y,
    # en el resto de filas, cada token seguido de su correspondiente embedding,
    # separando cada elemento con espacios simples. Ojo, los tokens pueden contener
    # espacios.
    vocab_size, embedding_dim = E.shape
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(f"{vocab_size} {embedding_dim}\n")
        for i in range(vocab_size):
            # Decodificamos el token real; los saltos de línea se escapan para no
            # romper el formato del fichero.
            token_str = (
                bpe.id2bytes[i]
                .decode("utf-8", errors="replace")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
            )
            values = " ".join(f"{x:.6f}" for x in E[i])
            f.write(f"{token_str} {values}\n")


def main():
    trainer = Trainer(
        corpus_fpath="data/corpus_full.txt",
        rng=np.random.default_rng(42),
        embedding_dim=100,
        window_size=5,
        epochs=5,
        lr=0.05,
        lr_min_factor=0.0001,
        neg_samples=5,
    )

    T, C = trainer.train()
    E = (T + C) / 2.0  # Matriz final de embeddings
    dump_embeddings("data/embeddings.txt", trainer.bpe, E)


if __name__ == "__main__":
    main()
