"""Construction, sauvegarde et chargement de l'index BM25 via bm25s."""
import pickle
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from src.data.types import Passage


class BM25Index:
    """
    Encapsule un index bm25s avec la liste ordonnée des identifiants de passages.

    bm25s gère sa propre tokenisation — on lui passe les textes bruts pour
    garantir la cohérence vocabulaire corpus/requêtes.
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
            for p in tqdm(corpus.values(), desc="Préparation textes")
        ]

        corpus_tokens = bm25s.tokenize(texts, show_progress=True)
        self._index = bm25s.BM25()
        self._index.index(corpus_tokens)
        print("Index BM25 construit.")

    def retrieve_batch(self, query_texts: List[str], top_k: int) -> List[List[tuple]]:
        """
        Recherche en batch : retourne pour chaque requête une liste de (pid, score).
        Plus rapide que des appels individuels car bm25s vectorise le calcul.
        """
        if self._index is None:
            raise RuntimeError("L'index n'est pas encore construit. Appelez build() d'abord.")

        import bm25s

        # bm25s tokenise les requêtes avec le même vocabulaire que le corpus
        query_tokens = bm25s.tokenize(query_texts, show_progress=False)
        results, scores = self._index.retrieve(
            query_tokens, k=min(top_k, len(self._pids))
        )

        batch_results = []
        for indices, scs in zip(results, scores):
            batch_results.append([
                (self._pids[int(idx)], float(sc))
                for idx, sc in zip(indices, scs)
            ])
        return batch_results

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
