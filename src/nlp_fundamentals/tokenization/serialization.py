"""Compatibility loader for trusted BPE pickle files."""

import pickle


class _TokenizerUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"__main__", "p1_bpe", "p1_bpe_incremental", "p1_incr_v2"}:
            if name == "ByteLevelBPE":
                from nlp_fundamentals.tokenization.bpe import ByteLevelBPE
                return ByteLevelBPE
            if name == "IncrementalByteLevelBPE":
                from nlp_fundamentals.tokenization.bpe_incremental import IncrementalByteLevelBPE
                return IncrementalByteLevelBPE
        return super().find_class(module, name)


def load_tokenizer(path):
    """Load a trusted tokenizer, including models saved under legacy names.

    Pickle is unsafe for untrusted input. This is not a security sandbox.
    """
    with open(path, "rb") as stream:
        return _TokenizerUnpickler(stream).load()
