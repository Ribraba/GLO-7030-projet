"""Construction, sauvegarde et chargement de l'index BM25."""
import pickle
from pathlib import Path
from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.data.types import Passage
from src.retrieval.bm25.tokenizer import tokenize


class BM25Index:
    """
    Encapsule un index BM25Okapi avec la liste ordonnée des identifiants de passages.
    Permet la sérialisation sur disque via pickle.
    """

    def __init__(self) -> None:
        self._index: Optional[BM25Okapi] = None
        # Liste des pid dans le même ordre que l'index BM25
        self._pids: List[str] = []

    def build(self, corpus: Dict[str, Passage]) -> None:
        """
        Construit l'index BM25 à partir du corpus.
        Le texte utilisé est la concaténation du titre et du corps du passage.
        """
        print(f"Construction de l'index BM25 sur {len(corpus):,} passages...")
        self._pids = list(corpus.keys())

        # Tokénisation du corpus complet (peut prendre quelques minutes)
        tokenized = [
            tokenize(f"{p.title} {p.text}" if p.title else p.text)
            for p in tqdm(corpus.values(), desc="Tokénisation")
        ]
        self._index = BM25Okapi(tokenized)
        print("Index BM25 construit.")

    def get_scores(self, query_tokens: List[str], top_k: int) -> List[tuple]:
        """
        Retourne les top_k (pid, score) pour une requête tokenisée.
        Les résultats sont triés par score décroissant.
        """
        if self._index is None:
            raise RuntimeError("L'index n'est pas encore construit. Appelez build() d'abord.")

        scores = self._index.get_scores(query_tokens)

        # Sélection des top_k indices par score décroissant
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self._pids[i], float(scores[i])) for i in top_indices]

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
        self._pids = data["pids"]
        print(f"Index chargé depuis {path} ({len(self._pids):,} passages)")

    @property
    def is_built(self) -> bool:
        """Indique si l'index est prêt à être interrogé."""
        return self._index is not None
