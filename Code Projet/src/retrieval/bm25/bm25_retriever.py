"""Retriever BM25 : implémente BaseRetriever via BM25Index."""
from pathlib import Path
from typing import Dict, Optional

from tqdm import tqdm

from src.data.types import Passage, Query, Results
from src.retrieval.base_retriever import BaseRetriever
from src.retrieval.bm25.bm25_index import BM25Index
from src.retrieval.bm25.tokenizer import tokenize


class BM25Retriever(BaseRetriever):
    """
    Système de recherche basé sur BM25 (Okapi BM25).
    Supporte la construction d'index, la recherche et la persistance sur disque.
    """

    def __init__(self, index_path: Optional[str] = None) -> None:
        self._bm25 = BM25Index()
        # Chemin optionnel pour charger/sauvegarder l'index automatiquement
        self._index_path = index_path

    def index(self, corpus: Dict[str, Passage]) -> None:
        """
        Construit l'index BM25.
        Si index_path est défini et le fichier existe, charge depuis le disque
        plutôt que de reconstruire.
        """
        if self._index_path and Path(self._index_path).exists():
            print(f"Index existant trouvé — chargement depuis {self._index_path}")
            self._bm25.load(self._index_path)
            return

        self._bm25.build(corpus)

        # Sauvegarde automatique si un chemin est configuré
        if self._index_path:
            self._bm25.save(self._index_path)

    def retrieve(self, queries: Dict[str, Query], top_k: int = 100) -> Results:
        """
        Retourne les top_k passages les plus pertinents pour chaque requête.
        Format de retour : {qid: [(pid, score), ...]} trié par score décroissant.
        """
        if not self._bm25.is_built:
            raise RuntimeError("L'index n'est pas prêt. Appelez index() d'abord.")

        results: Results = {}
        for qid, query in tqdm(queries.items(), desc="Recherche BM25"):
            tokens = tokenize(query.text)
            results[qid] = self._bm25.get_scores(tokens, top_k)
        return results

    def save_index(self, path: str) -> None:
        """Sauvegarde l'index BM25 sur disque."""
        self._bm25.save(path)

    def load_index(self, path: str) -> None:
        """Charge l'index BM25 depuis le disque."""
        self._bm25.load(path)
