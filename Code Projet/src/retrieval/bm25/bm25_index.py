"""Construction, sauvegarde et chargement de l'index BM25 via bm25s."""
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from tqdm import tqdm

from src.data.types import Passage
from src.retrieval.bm25.tokenizer import tokenize


class BM25Index:
    """
    Encapsule un index bm25s avec la liste ordonnée des identifiants de passages.

    bm25s utilise des matrices sparse (scipy) au lieu de listes Python — jusqu'à
    100× plus rapide que rank-bm25 sur de grands corpus.
    """

    def __init__(self) -> None:
        self._index = None
        self._pids: List[str] = []

    def build(self, corpus: Dict[str, Passage]) -> None:
        """Construit l'index BM25 à partir du corpus."""
        import bm25s

        print(f"Construction de l'index BM25 sur {len(corpus):,} passages...")
        self._pids = list(corpus.keys())

        texts = [
            f"{p.title} {p.text}" if p.title else p.text
            for p in tqdm(corpus.values(), desc="Tokénisation")
        ]

        # bm25s tokenise et indexe en une passe — beaucoup plus rapide que rank-bm25
        corpus_tokens = bm25s.tokenize(texts, show_progress=True)
        self._index = bm25s.BM25()
        self._index.index(corpus_tokens)
        print("Index BM25 construit.")

    def get_scores(self, query_tokens: List[str], top_k: int) -> List[tuple]:
        """Retourne les top_k (pid, score) pour une requête tokenisée."""
        if self._index is None:
            raise RuntimeError("L'index n'est pas encore construit. Appelez build() d'abord.")

        import bm25s

        # bm25s attend une liste de listes de tokens
        query = bm25s.tokenize([" ".join(query_tokens)], show_progress=False)
        results, scores = self._index.retrieve(query, k=min(top_k, len(self._pids)))

        # results[0] contient les indices dans self._pids
        return [
            (self._pids[int(idx)], float(score))
            for idx, score in zip(results[0], scores[0])
        ]

    def save(self, path: str) -> None:
        """Sérialise l'index sur disque."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"index": self._index, "pids": self._pids}, f)
        print(f"Index sauvegardé dans {path}")

    def load(self, path: str) -> None:
        """Charge l'index depuis le disque."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._index = data["index"]
        self._pids  = data["pids"]
        print(f"Index chargé depuis {path} ({len(self._pids):,} passages)")

    @property
    def is_built(self) -> bool:
        return self._index is not None
