# P1 - Tokenizador BPE Incremental (v2)
#
# Parte 1: el entrenamiento.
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
# Medid el tiempo de las dos versiones para varios tamaños de corpus y de vocabulario,
# y comentad los resultados.
#
# Parte 2: la codificación.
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

import heapq
import os
import pickle
from nlp_fundamentals.tokenization.serialization import load_tokenizer
import sys
import time
from typing import Dict, Iterable, List, Optional, Set, Tuple


class IncrementalByteLevelBPE:
    """
    Implementación optimizada (v2) de BPE a nivel de bytes:
    - Parte 1: Entrenamiento incremental con arrays enlazados, índice invertido y montículo.
    - Parte 2: Codificación eficiente según la prioridad de los pares presentes.
    """

    def __init__(self):
        self.merges: List[Tuple[bytes, bytes]] = []
        self.vocab: Dict[bytes, int] = {bytes([i]): i for i in range(256)}
        self.id2bytes: List[bytes] = [bytes([i]) for i in range(256)]

    @staticmethod
    def _to_byte_tokens(s: str) -> List[bytes]:
        return [bytes([x]) for x in s.encode("utf-8")]

    def train(
        self,
        lines: Iterable[str],
        vocab_size: int = 1000,
        max_merges: Optional[int] = None,
    ):
        self.merges = []
        self.vocab = {bytes([i]): i for i in range(256)}
        self.id2bytes = [bytes([i]) for i in range(256)]

        num_merges = max_merges if max_merges is not None else max(0, vocab_size - 256)
        if num_merges == 0:
            return

        # 1. Serialización del corpus en arrays enlazados
        val = []
        prev_ptrs = []
        next_ptrs = []

        for line in lines:
            line_bytes = line.encode("utf-8")
            if not line_bytes:
                continue

            start = len(val)
            length = len(line_bytes)

            for i, b in enumerate(line_bytes):
                curr = start + i
                val.append(bytes([b]))
                prev_ptrs.append(curr - 1 if i > 0 else -1)
                next_ptrs.append(curr + 1 if i < length - 1 else -1)

        total_nodes = len(val)
        if total_nodes < 2:
            return

        # 2. Índice invertido: par -> posiciones iniciales
        pair_positions = {}
        for i in range(total_nodes):
            nxt = next_ptrs[i]
            if nxt != -1:
                p = (val[i], val[nxt])
                if p not in pair_positions:
                    pair_positions[p] = set()
                pair_positions[p].add(i)

        # 3. Montículo binario (-frecuencia, primera aparición para desempate)
        heap = []
        for p, positions in pair_positions.items():
            heap.append((-len(positions), min(positions), p))
        heapq.heapify(heap)

        # 4. Proceso iterativo de fusiones
        for _ in range(num_merges):
            best_pair = None

            # Extracción del par con lazy update
            while heap:
                neg_freq, min_pos, p = heapq.heappop(heap)

                if p not in pair_positions:
                    continue

                positions = pair_positions[p]
                curr_freq = len(positions)
                if curr_freq == 0:
                    del pair_positions[p]
                    continue

                curr_min_pos = min(positions)
                if curr_freq != -neg_freq or curr_min_pos != min_pos:
                    heapq.heappush(heap, (-curr_freq, curr_min_pos, p))
                    continue

                best_pair = p
                break

            if best_pair is None or len(pair_positions[best_pair]) <= 1:
                break

            p0, p1 = best_pair
            merged_bytes = p0 + p1
            occurrences = sorted(pair_positions[best_pair])
            del pair_positions[best_pair]

            modified_pairs = set()

            for i in occurrences:
                j = next_ptrs[i]
                if j == -1 or val[i] != p0 or val[j] != p1:
                    continue

                p_prev = prev_ptrs[i]
                n_next = next_ptrs[j]

                # Eliminar pares antiguos del índice
                if p_prev != -1:
                    left_pair = (val[p_prev], val[i])
                    if left_pair in pair_positions:
                        pair_positions[left_pair].discard(p_prev)
                        if not pair_positions[left_pair]:
                            del pair_positions[left_pair]
                    modified_pairs.add(left_pair)

                if n_next != -1:
                    right_pair = (val[j], val[n_next])
                    if right_pair in pair_positions:
                        pair_positions[right_pair].discard(j)
                        if not pair_positions[right_pair]:
                            del pair_positions[right_pair]
                    modified_pairs.add(right_pair)

                # Unir nodos en la lista
                val[i] = merged_bytes
                next_ptrs[i] = n_next
                if n_next != -1:
                    prev_ptrs[n_next] = i

                val[j] = None
                prev_ptrs[j] = -1
                next_ptrs[j] = -1

                # Registrar nuevos pares vecinos
                if p_prev != -1:
                    new_left = (val[p_prev], val[i])
                    if new_left not in pair_positions:
                        pair_positions[new_left] = set()
                    pair_positions[new_left].add(p_prev)
                    modified_pairs.add(new_left)

                if n_next != -1:
                    new_right = (val[i], val[n_next])
                    if new_right not in pair_positions:
                        pair_positions[new_right] = set()
                    pair_positions[new_right].add(i)
                    modified_pairs.add(new_right)

                modified_pairs.add(best_pair)

            # Reencolar pares modificados en el montículo
            for p in modified_pairs:
                if p in pair_positions and pair_positions[p]:
                    heapq.heappush(heap, (-len(pair_positions[p]), min(pair_positions[p]), p))

            self.merges.append(best_pair)
            self.vocab[merged_bytes] = len(self.id2bytes)
            self.id2bytes.append(merged_bytes)

    def encode(self, text: str) -> List[int]:
        byte_list = [bytes([b]) for b in text.encode("utf-8")]
        n = len(byte_list)
        if n == 0:
            return []
        if n == 1:
            return [self.vocab[byte_list[0]]]

        ranks = {pair: r for r, pair in enumerate(self.merges)}

        val = list(byte_list)
        prev_ptrs = [i - 1 for i in range(n)]
        next_ptrs = [i + 1 for i in range(n)]
        next_ptrs[-1] = -1

        heap = []
        for i in range(n - 1):
            pair = (val[i], val[i + 1])
            if pair in ranks:
                heap.append((ranks[pair], i, pair))
        heapq.heapify(heap)

        while heap:
            rank, i, pair = heapq.heappop(heap)
            j = next_ptrs[i]

            if j == -1 or val[i] != pair[0] or val[j] != pair[1]:
                continue

            merged = pair[0] + pair[1]
            p_prev = prev_ptrs[i]
            n_next = next_ptrs[j]

            val[i] = merged
            next_ptrs[i] = n_next
            if n_next != -1:
                prev_ptrs[n_next] = i

            val[j] = None
            prev_ptrs[j] = -1
            next_ptrs[j] = -1

            if p_prev != -1:
                new_left = (val[p_prev], val[i])
                if new_left in ranks:
                    heapq.heappush(heap, (ranks[new_left], p_prev, new_left))

            if n_next != -1:
                new_right = (val[i], val[n_next])
                if new_right in ranks:
                    heapq.heappush(heap, (ranks[new_right], i, new_right))

        ids = []
        curr = 0
        while curr != -1:
            if val[curr] is not None:
                ids.append(self.vocab[val[curr]])
            curr = next_ptrs[curr]
        return ids

    def decode(self, ids: List[int]) -> str:
        raw_bytes = b"".join(self.id2bytes[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> List[str]:
        ids = self.encode(text)
        return [self.id2bytes[i].decode("utf-8", errors="replace") for i in ids]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso:")
        print("  python -m nlp_fundamentals.tokenization.bpe_incremental train <corpus> <modelo> [vocab_size]")
        print("  python -m nlp_fundamentals.tokenization.bpe_incremental eval <modelo> <texto>")
        print("  python -m nlp_fundamentals.tokenization.bpe_incremental compare <corpus> [vocab_size]")
        sys.exit(1)

    cmd = sys.argv[1].lower()

    if cmd == "train":
        corpus_path, model_path = sys.argv[2], sys.argv[3]
        target_vsize = int(sys.argv[4]) if len(sys.argv) > 4 else 500

        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.rstrip("\r\n") for line in f]

        from nlp_fundamentals.tokenization.bpe_incremental import IncrementalByteLevelBPE

        bpe = IncrementalByteLevelBPE()
        bpe.train(lines, vocab_size=target_vsize)

        with open(model_path, "wb") as f:
            pickle.dump(bpe, f)

        print(f"Modelo incremental guardado en {model_path}")
        print(f"Vocabulario: {len(bpe.vocab)} tokens ({len(bpe.merges)} fusiones)")

    elif cmd == "eval":
        model_path, text = sys.argv[2], sys.argv[3]

        if os.path.isfile(text):
            with open(text, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()

        bpe = load_tokenizer(model_path)

        ids = bpe.encode(text)
        decoded = bpe.decode(ids)

        print("Tokens:", bpe.tokenize(text))
        print("IDs:", ids)
        print("Decoded:", repr(decoded))
        print("Texto intacto:", text == decoded)

    elif cmd == "compare":
        from nlp_fundamentals.tokenization.bpe import ByteLevelBPE

        corpus_path = sys.argv[2]
        v_size = int(sys.argv[3]) if len(sys.argv) > 3 else 400

        with open(corpus_path, "r", encoding="utf-8", errors="replace") as f:
            lines = [line.rstrip("\r\n") for line in f]

        print(f"Entrenando v1 (vocab_size={v_size})...")
        t0 = time.perf_counter()
        bpe_v1 = ByteLevelBPE()
        bpe_v1.train(lines, vocab_size=v_size)
        t_v1 = time.perf_counter() - t0

        print(f"Entrenando v2 (vocab_size={v_size})...")
        t0 = time.perf_counter()
        bpe_v2 = IncrementalByteLevelBPE()
        bpe_v2.train(lines, vocab_size=v_size)
        t_v2 = time.perf_counter() - t0

        print(f"Tiempo v1: {t_v1:.4f} s | Tiempo v2: {t_v2:.4f} s (Speedup: {t_v1 / t_v2:.2f}x)")
        print("Mismas fusiones:", bpe_v1.merges == bpe_v2.merges)

        sample = "Anybody for carpeting in Bosnia/Serbia?"
        ids1 = bpe_v1.encode(sample)
        ids2 = bpe_v2.encode(sample)
        print("Mismos IDs en encode:", ids1 == ids2)