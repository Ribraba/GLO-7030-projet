"""Retriever BM25 : implémente BaseRetriever via BM25Index."""
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from src.data.types import Passage, Query, Results
from src.retrieval.base_retriever import BaseRetriever
from src.retrieval.bm25.bm25_index import BM25Index
from src.retrieval.bm25.tokenizer import tokenize


def _search_worker(args: Tuple) -> Tuple[str, List]:
    """Fonction de recherche exécutée dans un worker — doit être au niveau module."""
    qid, query_text, bm25, top_k = args
    tokens = tokenize(query_text)
    return qid, bm25.get_scores(tokens, top_k)


class BM25Retriever(BaseRetriever):
    """
    Système de recherche basé sur BM25 (Okapi BM25).
    Supporte la construction d'index, la recherche parallèle et la persistance.
    """

    def __init__(self, index_path: Optional[str] = None, n_workers: int = 1) -> None:
        self._bm25 = BM25Index()
        self._index_path = index_path
        self._n_workers  = n_workers

    def index(self, corpus: Dict[str, Passage]) -> None:
        """
        Construit l'index BM25.
        Si index_path est défini et le fichier existe, charge depuis le disque.
        """
        if self._index_path and Path(self._index_path).exists():
            print(f"Index existant trouvé — chargement depuis {self._index_path}")
            self._bm25.load(self._index_path)
            return

        self._bm25.build(corpus)

        if self._index_path:
            self._bm25.save(self._index_path)

    def retrieve(self, queries: Dict[str, Query], top_k: int = 100) -> Results:
        """
        Retourne les top_k passages les plus pertinents pour chaque requête.
        Utilise le multiprocessing si n_workers > 1.
        Format de retour : {qid: [(pid, score), ...]} trié par score décroissant.
        """
        if not self._bm25.is_built:
            raise RuntimeError("L'index n'est pas prêt. Appelez index() d'abord.")

        tasks = [(qid, q.text, self._bm25, top_k) for qid, q in queries.items()]

        if self._n_workers > 1:
            print(f"Recherche BM25 en parallèle ({self._n_workers} workers)...")
            with mp.Pool(self._n_workers) as pool:
                pairs = list(tqdm(
                    pool.imap(_search_worker, tasks, chunksize=10),
                    total=len(tasks),
                    desc="Recherche BM25",
                ))
        else:
            pairs = [
                _search_worker(task)
                for task in tqdm(tasks, desc="Recherche BM25")
            ]

        return dict(pairs)

    def save_index(self, path: str) -> None:
        """Sauvegarde l'index BM25 sur disque."""
        self._bm25.save(path)

    def load_index(self, path: str) -> None:
        """Charge l'index BM25 depuis le disque."""
        self._bm25.load(path)
