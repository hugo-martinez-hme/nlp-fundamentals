# P1 - Tokenizador BPE de nivel byte
#
# Cada línea del corpus es un documento.
#
# Vamos a implementar nuestra propia versión del tokenizador BPE, teniendo en
# cuenta estos dos puntos:
#
# * Los símbolos básicos son los 256 bytes, no caracteres. Como en la familia GPT.
# * No hay pretokenización, como en la versión de SentencePiece. El documento
#   entero es una sola secuencia, así que las fusiones pueden cruzar espacios y
#   puntuación: veréis tokens como "el gato " o "ción.", y está bien.
#
# Como dependencias externas, solo se podrán usar matplotlib y similares, en caso
# necesario.
#
# Peso de cada parte de la práctica en la nota:
# * v1: 7/10
# * v2 (parte 1): 2/10
# * v2 (parte 2): 1/10

import pickle
from nlp_fundamentals.tokenization.serialization import load_tokenizer
import sys
from typing import Dict, Iterable, List, Optional, Tuple


class ByteLevelBPE:
    """
    Implementación básica (v1) de BPE a nivel de bytes.

    - Los tokens iniciales son bytes individuales (0..255).
    - Durante el entrenamiento se obtienen los pares de tokens adyacentes más
      frecuentes y se fusionan, todo ello de forma iterativa.
    - La codificación (`encode`) aplica las fusiones aprendidas en orden.
    """

    def __init__(self):
        # Un token es siempre un `bytes`, de principio a fin: los de un byte con los
        # que se empieza y los que va creando cada fusión. Se concatenan con `+`,
        # sirven de clave de diccionario y se decodifican a texto directamente.
        self.merges: List[Tuple[bytes, bytes]] = []
        self.vocab: Dict[bytes, int] = {bytes([i]): i for i in range(256)}
        self.id2bytes: List[bytes] = [bytes([i]) for i in range(256)]

    @staticmethod
    def _to_byte_tokens(s: str) -> List[bytes]:
        """
        Devuelve el texto como una lista de tokens de un byte cada uno
        """
        return [bytes([x]) for x in s.encode("utf-8")]

    @staticmethod
    def _count_pairs(lines_tokens: List[List[bytes]]) -> Dict[Tuple[bytes, bytes], int]:
        """
        Obtiene las frecuencias de pares de tokens adyacentes en todas las líneas.

        Los pares no cruzan la frontera entre documentos: el último token de una
        línea no forma par con el primero de la siguiente.
        """
        counts = {}
        for line in lines_tokens:
            # Usamos dos bucles para no mezclar tokens de líneas distintas.
            for pair in zip(line, line[1:]):
                counts[pair] = counts.get(pair, 0) + 1
        return counts

    @staticmethod
    def _merge_pair(tokens: List[bytes], pair: Tuple[bytes, bytes]) -> List[bytes]:
        """
        Fusiona todas las ocurrencias del par `pair` en una secuencia de tokens, de
        izquierda a derecha y sin solapamiento.
        """
        if len(tokens) < 2:
            return list(tokens)

        res = []
        merged = pair[0] + pair[1]
        i = 0
        n = len(tokens)

        while i < n:
            if i < n - 1 and (tokens[i], tokens[i + 1]) == pair:
                res.append(merged)
                i += 2
            else:
                res.append(tokens[i])
                i += 1

        return res

    def train(
        self,
        lines: Iterable[str],
        vocab_size: int = 1000,
        max_merges: Optional[int] = None,
    ):
        """
        Aprende las fusiones del BPE y construye los vocabularios de forma directa:
        en cada vuelta, se recuentan los pares sobre todo el corpus y se fusiona el
        más frecuente.

        `vocab_size` es el tamaño del vocabulario, y como los 256 bytes sueltos ya
        cuentan, salen `vocab_size - 256` fusiones. `max_merges`, si se le pasa,
        manda sobre esa cuenta y fija el número de fusiones directamente. Se para
        también si el par más frecuente aparece una sola vez.
        """
        # Cuidado con el coste. Empezad con valores pequeños de `vocab_size`.
        self.merges = []
        self.vocab = {bytes([i]): i for i in range(256)}
        self.id2bytes = [bytes([i]) for i in range(256)]

        corpus = [self._to_byte_tokens(line) for line in lines]
        target_merges = max_merges if max_merges is not None else max(0, vocab_size - 256)

        for _ in range(target_merges):
            counts = self._count_pairs(corpus)
            if not counts:
                break

            best = max(counts, key=counts.get)
            if counts[best] <= 1:
                break

            corpus = [self._merge_pair(doc, best) for doc in corpus]

            self.merges.append(best)
            new_tok = best[0] + best[1]
            self.vocab[new_tok] = len(self.id2bytes)
            self.id2bytes.append(new_tok)

    def _apply_merges(self, text: str) -> List[bytes]:
        """Aplica la lista de fusiones en orden sobre una cadena."""
        tokens = self._to_byte_tokens(text)
        for pair in self.merges:
            tokens = self._merge_pair(tokens, pair)
        return tokens

    def encode(self, text: str) -> List[int]:
        """
        Convierte el texto de entrada en una lista de token IDs.

        También de la forma directa: se parte de los bytes sueltos y se aplican
        las fusiones aprendidas en orden, cada una sobre todo el texto, de izquierda
        a derecha y sin solapar.
        """
        tokens = self._apply_merges(text)
        return [self.vocab[t] for t in tokens]

    def decode(self, ids: List[int]) -> str:
        """
        Convierte una lista de token IDs en texto.
        """
        # Cuidado al pasar de bytes a str: como las fusiones son de bytes, un token
        # puede cortar un carácter UTF-8 por la mitad. Decodificad con
        # `errors="replace"` si no queréis que falle con los acentos y las comillas
        # tipográficas del corpus.
        raw_bytes = b"".join(self.id2bytes[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> List[str]:
        """
        Tokeniza un texto: los tokens tal y como los ve el modelo, no los ids.
        """
        # Mismo cuidado con `errors="replace"` que en `decode`.
        tokens = self._apply_merges(text)
        return [t.decode("utf-8", errors="replace") for t in tokens]


if __name__ == "__main__":
    cmd = sys.argv[1]

    if cmd == "train":
        corpus_path, model_path = sys.argv[2], sys.argv[3]
        target_vsize = int(sys.argv[4]) if len(sys.argv) > 4 else 500

        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.rstrip("\r\n") for line in f]

        from nlp_fundamentals.tokenization.bpe import ByteLevelBPE

        bpe = ByteLevelBPE()
        bpe.train(lines, vocab_size=target_vsize)

        with open(model_path, "wb") as f:
            pickle.dump(bpe, f)

        print(f"Modelo guardado en {model_path}")
        print(f"Vocabulario: {len(bpe.vocab)} tokens ({len(bpe.merges)} fusiones)")

    elif cmd == "eval":
        model_path, text = sys.argv[2], sys.argv[3]

        bpe = load_tokenizer(model_path)

        ids = bpe.encode(text)
        decoded = bpe.decode(ids)

        print("Tokens:", bpe.tokenize(text))
        print("IDs:", ids)
        print("Decoded:", repr(decoded))
        print("Texto intacto:", text == decoded)

# TODO v2: en un fichero aparte (`p1_bpe_incremental.py`).
#
#
# Parte 1: el entrenamiento.
#
# La versión anterior recuenta todos los pares del corpus cada vez que fusiona uno,
# lo cual es muy ineficiente (coste: fusiones x longitud del corpus). Pero fusionar
# un par solo cambia los pares que tocan las posiciones fusionadas: el resto del
# corpus sigue igual.
#
# Escribid una segunda implementación que mantenga el recuento de pares al día en
# lugar de rehacerlo. Tendréis que decidir vosotros cómo representar el corpus para
# poder fusionar en una posición sin mover lo que haya alrededor, cómo saber en qué
# posiciones aparece cada par, y cómo encontrar el par más frecuente sin recorrer
# todos los pares en cada vuelta.
#
# El resultado ha de ser exactamente el mismo que en la versión "ingenua" anterior.
#
# Medid el tiempo de las dos versiones para varios tamaños de corpus y de vocabulario,
# y comentad los resultados.
#
#
# Parte 2: la codificación.
#
# Con el modelo ya entrenado, mirad ahora cómo codifica vuestro `encode`: recorre
# las fusiones aprendidas en orden y aplica cada una sobre todo el texto. El coste
# vuelve a ser fusiones x longitud del texto.
#
# Escribid un `encode` cuyo coste no dependa de cuántas fusiones tenga el modelo, sino
# de cuántas aplican de verdad en el texto que estáis codificando. Tiene que devolver
# exactamente los mismos ids que el original: comprobadlo sobre varios documentos
# antes de medir nada.
#
# Para medirlo hay que variar el tamaño del modelo, no la longitud del texto. Entrenad
# con vocab_size 2000 y con 10000, codificad los mismos documentos con los dos modelos
# y comparad las cuatro medidas. ¿Cómo crece cada versión al crecer el modelo?