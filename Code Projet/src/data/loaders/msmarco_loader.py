"""Chargeur MS MARCO : lit les fichiers au format BEIR produits par msmarco_downloader."""
from pathlib import Path
from typing import Dict

from src.data.base_dataset import BaseDataset
from src.data.io_utils import load_corpus_jsonl, load_queries_jsonl, load_qrels_tsv
from src.data.types import Passage, Query, Qrels


class MSMarcoLoader(BaseDataset):
    """
    Charge MS MARCO depuis les fichiers au format BEIR dans data_dir/msmarco/.
    Si les fichiers sont absents, les télécharge automatiquement via msmarco_downloader.
    """

    def __init__(self, data_dir: str = "data/") -> None:
        self.root = Path(data_dir) / "msmarco"

    def _ensure_downloaded(self) -> None:
        corpus = self.root / "corpus.jsonl"
        queries = self.root / "queries.jsonl"
        qrels_dev = self.root / "qrels" / "dev.tsv"
        if not (corpus.exists() and queries.exists() and qrels_dev.exists()):
            print("MS MARCO files not found — downloading...")
            from src.data.loaders.msmarco_downloader import download_msmarco
            download_msmarco(str(self.root.parent))

    def load_corpus(self) -> Dict[str, Passage]:
        """Charge le corpus MS MARCO complet."""
        self._ensure_downloaded()
        return load_corpus_jsonl(str(self.root / "corpus.jsonl"))

    def load_queries(self, split: str = "dev") -> Dict[str, Query]:
        """Charge toutes les requêtes MS MARCO (le split est géré par les qrels)."""
        self._ensure_downloaded()
        # Toutes les requêtes sont dans queries.jsonl ; les qrels filtrent par split
        return load_queries_jsonl(str(self.root / "queries.jsonl"))

    def load_qrels(self, split: str = "dev") -> Qrels:
        """Charge les jugements de pertinence pour le split demandé."""
        self._ensure_downloaded()
        path = self.root / "qrels" / f"{split}.tsv"
        if not path.exists():
            raise FileNotFoundError(f"Qrels introuvables : {path}")
        return load_qrels_tsv(str(path))
