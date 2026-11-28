"""Small deterministic smoke tests; no external data required."""
import contextlib
import io
import random
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

from nlp_fundamentals.tokenization.bpe import ByteLevelBPE
from nlp_fundamentals.tokenization.bpe_incremental import IncrementalByteLevelBPE
from nlp_fundamentals.tokenization.serialization import load_tokenizer
from nlp_fundamentals.classification.logistic import LogisticRegression, get_text_embedding, standardize_features
from nlp_fundamentals.classification.softmax import SoftmaxRegression, confusion_matrix, compute_metrics
from nlp_fundamentals.embeddings.skipgram_vectorized import VectorizedTrainer


class TokenizerTests(unittest.TestCase):
    def test_roundtrip_and_equivalence(self):
        corpus = ["hola mundo", "hola mundo!", "mañana 🌍", "mañana 🌍", "aaaaa", "aaaaa", "", "abc abc"]
        for size in (256, 270, 320):
            base, incremental = ByteLevelBPE(), IncrementalByteLevelBPE()
            base.train(corpus, vocab_size=size)
            incremental.train(corpus, vocab_size=size)
            self.assertEqual(base.merges, incremental.merges)
            self.assertEqual(base.vocab, incremental.vocab)
            for text in corpus + ["¡Hola! 中文 🐍", "", "x", "aaaaaaa"]:
                self.assertEqual(base.encode(text), incremental.encode(text))
                self.assertEqual(incremental.decode(incremental.encode(text)), text)

    def test_document_boundaries(self):
        for cls in (ByteLevelBPE, IncrementalByteLevelBPE):
            model = cls()
            model.train(["a", "b", "a", "b"], vocab_size=300)
            self.assertEqual(model.merges, [])

    def test_random_small_corpora(self):
        rng = random.Random(42)
        for _ in range(25):
            corpus = ["".join(rng.choices("abc é", k=30)) for _ in range(5)]
            base, incremental = ByteLevelBPE(), IncrementalByteLevelBPE()
            base.train(corpus, vocab_size=290)
            incremental.train(corpus, vocab_size=290)
            self.assertEqual(base.merges, incremental.merges)
            for text in corpus:
                self.assertEqual(base.encode(text), incremental.encode(text))


    def test_legacy_pickle_names(self):
        for cls, module in ((ByteLevelBPE, "bpe"), (IncrementalByteLevelBPE, "bpe_incremental")):
            model = cls()
            model.train(["hola hola", "hola mundo"], vocab_size=270)
            payload = pickle.dumps(model, protocol=0)
            canonical = f"cnlp_fundamentals.tokenization.{module}\n{cls.__name__}\n".encode()
            self.assertIn(canonical, payload)
            for legacy in ("__main__", f"p1_{module}"):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "model.plk"
                    path.write_bytes(payload.replace(canonical, f"c{legacy}\n{cls.__name__}\n".encode()))
                    loaded = load_tokenizer(path)
                    self.assertIsInstance(loaded, cls)
                    self.assertEqual(model.encode("hola mundo"), loaded.encode("hola mundo"))

    def test_module_cli_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("hola hola\nhola mundo\n", encoding="utf-8")
            for module, cls in (("bpe", ByteLevelBPE), ("bpe_incremental", IncrementalByteLevelBPE)):
                model_path = Path(tmp) / f"{module}.plk"
                cmd = [sys.executable, "-m", f"nlp_fundamentals.tokenization.{module}"]
                subprocess.run([*cmd, "train", str(corpus), str(model_path), "270"], check=True, capture_output=True)
                model = load_tokenizer(model_path)
                self.assertIsInstance(model, cls)
                result = subprocess.run([*cmd, "eval", str(model_path), "¡hola!"], check=True, capture_output=True, text=True)
                self.assertIn("Texto intacto: True", result.stdout)


class ClassifierTests(unittest.TestCase):
    def test_binary(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        y = np.array([0, 0, 1, 1])
        model = LogisticRegression(1, lr=0.5, rng=np.random.default_rng(42))
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(X, y, epochs=100)
        np.testing.assert_array_equal(model.predict(X), y)

    def test_softmax_and_metrics(self):
        X = np.eye(3, dtype=np.float32)
        y = np.arange(3)
        model = SoftmaxRegression(3, 3, lr=0.5, rng=np.random.default_rng(42))
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(X, y, epochs=100)
        np.testing.assert_allclose(model.forward(X).sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(model.predict(X), y)
        cm = confusion_matrix(y, model.predict(X), 3)
        np.testing.assert_array_equal(cm, np.eye(3))
        self.assertEqual(compute_metrics(cm)[3], 1.0)

    def test_document_features(self):
        model = ByteLevelBPE()
        E = np.ones((256, 4), dtype=np.float32)
        np.testing.assert_allclose(get_text_embedding("abc", model, E, normalize=True), 0.5)
        np.testing.assert_array_equal(get_text_embedding("", model, E), np.zeros(4))
        train, test = standardize_features(np.array([[1., 5.], [3., 5.]]), np.array([[5., 5.]]))
        np.testing.assert_allclose(train, [[-1., 0.], [1., 0.]])
        np.testing.assert_allclose(test, [[3., 0.]])


class SkipGramTests(unittest.TestCase):
    def test_pairs_stay_within_documents(self):
        trainer = VectorizedTrainer.__new__(VectorizedTrainer)
        trainer.corpus = [[0, 1, 2], [3, 4, 5]]
        trainer.window_size = 2
        trainer.rng = np.random.default_rng(42)
        centers, contexts = trainer._generate_pairs_epoch()
        self.assertGreater(len(centers), 0)
        self.assertTrue(np.all(centers // 3 == contexts // 3))
        self.assertTrue(np.all(centers != contexts))


if __name__ == "__main__":
    unittest.main()
