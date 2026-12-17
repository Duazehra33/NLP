"""Word2Vec training, GloVe loading, and built-in fallback embeddings."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from gensim.models import Word2Vec, KeyedVectors
from gensim.utils import simple_preprocess


def tokenize(text: str) -> list[str]:
    return simple_preprocess(str(text), deacc=True, min_len=2)


def train_word2vec(
    sentences: list[list[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    sg: int = 1,
    epochs: int = 50,
    workers: int = 4,
) -> Word2Vec:
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=workers,
        seed=42,
    )
    model.train(sentences, total_examples=len(sentences), epochs=epochs)
    return model


def find_glove_file() -> Path | None:
    """Find local glove.6B.100d.txt in the project."""
    candidates = [
        Path("data/glove.6B.100d.txt"),
        Path("glove.6B.100d.txt"),
        Path("../data/glove.6B.100d.txt"),
        Path("../glove.6B.100d.txt"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    for p in Path(".").rglob("glove*.txt"):
        if p.is_file():
            return p
    return None


def load_glove(path: str | Path, limit: int | None = None) -> KeyedVectors:
    """Load full 331MB GloVe text file (auto-detects header)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GloVe file not found at '{path}'.")

    with open(path, "rb") as f:
        first_line = f.readline().decode("utf-8", errors="ignore").strip()

    parts = first_line.split()
    has_header = len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit()

    if has_header:
        return KeyedVectors.load_word2vec_format(str(path), binary=False, limit=limit)
    return KeyedVectors.load_word2vec_format(
        str(path), binary=False, no_header=True, limit=limit
    )


def document_vector(text: str, kv, vector_size: int) -> np.ndarray:
    """Mean-pool word vectors for a document."""
    vectors = []
    for w in tokenize(text):
        if w in kv:
            vec = np.asarray(kv[w], dtype=np.float32).ravel()
            if vec.shape[0] == vector_size:
                vectors.append(vec)
    if not vectors:
        return np.zeros(vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def analogy(kv, positive: list[str], negative: list[str], topn: int = 5):
    """Safe vector analogy: positive - negative."""
    if hasattr(kv, "key_to_index"):
        available = set(kv.key_to_index)
    elif hasattr(kv, "index_to_key"):
        available = set(kv.index_to_key)
    else:
        available = set(kv.vectors.keys())

    pos = [w.lower() for w in positive if w.lower() in available]
    neg = [w.lower() for w in negative if w.lower() in available]
    if not pos:
        return []
    return kv.most_similar(positive=pos, negative=neg, topn=topn)


# Built-in 16-D fallback model (used only if local GloVe file is absent)
MINI_GLOVE = {
    "king":     [1.0, 0.85, 0.90, 0.10,  0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.8, 0.1, 0.1, 0.0],
    "queen":    [1.0, 0.85, 0.10, 0.90,  0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.8, 0.1, 0.1, 0.0],
    "man":      [0.1, 0.90, 0.90, 0.05,  0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.05, 0.1, 0.1, 0.0],
    "woman":    [0.1, 0.90, 0.05, 0.90,  0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.05, 0.1, 0.1, 0.0],
    "prince":   [0.85, 0.75, 0.85, 0.10, 0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.7, 0.0, 0.1, 0.0],
    "princess": [0.85, 0.75, 0.10, 0.85, 0.05, 0.0, 0.0, 0.0,  0.1, 0.0, 0.0, 0.0,  0.7, 0.0, 0.1, 0.0],
    "dog":      [0.0, 0.1, 0.0, 0.0,  0.90, 0.85, 0.70, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
    "cat":      [0.0, 0.1, 0.0, 0.0,  0.85, 0.90, 0.65, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
    "fox":      [0.0, 0.1, 0.0, 0.0,  0.75, 0.75, 0.95, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0],
    "paris":    [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.90, 0.15, 0.85, 0.0,  0.0, 0.0, 0.0, 0.0],
    "france":   [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.90, 0.85, 0.10, 0.0,  0.0, 0.0, 0.0, 0.0],
    "london":   [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.80, 0.15, 0.10, 0.90, 0.0, 0.0, 0.0, 0.0],
    "england":  [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.80, 0.80, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0],
    "free":     [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.90, 0.80, 0.75, 0.70],
    "win":      [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.90, 0.75, 0.85, 0.70],
    "winner":   [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.90, 0.75, 0.90, 0.70],
    "prize":    [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.85, 0.80, 0.85, 0.75],
    "claim":    [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.80, 0.85, 0.75, 0.80],
    "urgent":   [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.75, 0.90, 0.70, 0.85],
    "offer":    [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.80, 0.75, 0.85, 0.75],
    "text":     [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.55, 0.60, 0.55, 0.95],
    "call":     [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.50, 0.60, 0.55, 0.90],
    "mobile":   [0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.50, 0.55, 0.55, 0.88],
    "meet":     [0.0, 0.1, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.1, 0.1, 0.1, 0.3],
    "home":     [0.0, 0.1, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.1, 0.1, 0.3],
    "today":    [0.0, 0.1, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0,  0.0, 0.1, 0.1, 0.3],
}


class MiniEmbeddings:
    def __init__(self, table: dict[str, list[float]] | None = None, dim: int = 16):
        raw = table or MINI_GLOVE
        self.vectors = {}
        for w, v in raw.items():
            arr = np.asarray(v, dtype=np.float32).ravel()
            if arr.shape[0] < dim:
                arr = np.pad(arr, (0, dim - arr.shape[0]))
            elif arr.shape[0] > dim:
                arr = arr[:dim]
            self.vectors[w.lower()] = arr
        self.index_to_key = list(self.vectors.keys())
        self.key_to_index = {w: i for i, w in enumerate(self.index_to_key)}
        self.vector_size = dim

    def __contains__(self, w: str) -> bool:
        return w.lower() in self.vectors

    def __getitem__(self, w: str) -> np.ndarray:
        return self.vectors[w.lower()]

    def similarity(self, a: str, b: str) -> float:
        va, vb = self.vectors[a.lower()], self.vectors[b.lower()]
        return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-9))

    def most_similar(self, positive=None, negative=None, topn: int = 5):
        positive = [positive] if isinstance(positive, str) else list(positive or [])
        negative = [negative] if isinstance(negative, str) else list(negative or [])
        pos = [w.lower() for w in positive if w.lower() in self.vectors]
        neg = [w.lower() for w in negative if w.lower() in self.vectors]
        if not pos and not neg:
            return []
        target = (
            np.sum([self.vectors[w] for w in pos], axis=0)
            - np.sum([self.vectors[w] for w in neg], axis=0)
        )
        tnorm = np.linalg.norm(target) + 1e-9
        exclude = set(pos) | set(neg)
        scored = []
        for w, v in self.vectors.items():
            if w in exclude:
                continue
            sim = float(np.dot(target, v) / (tnorm * (np.linalg.norm(v) + 1e-9)))
            scored.append((w, sim))
        scored.sort(key=lambda x: -x[1])
        return scored[:topn]


def get_offline_glove() -> MiniEmbeddings:
    return MiniEmbeddings()