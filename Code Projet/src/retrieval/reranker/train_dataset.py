"""
Dataset d'entraînement MS MARCO pour le reranker Mistral pointwise.

Chaque exemple est un triplet (requête, passage, label) formaté comme prompt.
Label 1 = pertinent ("yes"), label 0 = non pertinent ("no").

Sources :
  - Requêtes     : data/msmarco/queries.jsonl (déjà téléchargé localement)
  - Passages pos/neg : "sentence-transformers/msmarco-hard-negatives" (streaming HF)

Token HuggingFace : copier .env.example → .env et renseigner HF_TOKEN.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from torch.utils.data import Dataset

load_dotenv()


PROMPT_TEMPLATE = (
    "Query: {query}\n"
    "Passage: {passage}\n"
    "Is this passage relevant to the query? Answer yes or no:"
)


def _get_hf_token() -> Optional[str]:
    """Lit le token HuggingFace depuis .env (via HF_TOKEN)."""
    return os.environ.get("HF_TOKEN") or None


def _load_queries(queries_path: str) -> Dict[str, str]:
    """
    Charge toutes les requêtes MS MARCO depuis queries.jsonl.
    Retourne {qid_str: texte_requête}.
    """
    queries: Dict[str, str] = {}
    with open(queries_path) as f:
        for line in f:
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj["text"]
    print(f"{len(queries):,} requêtes chargées depuis {queries_path}")
    return queries


class MSMarcoRerankerDataset(Dataset):
    """
    Dataset pointwise chargé en streaming : un (prompt, label) par exemple.

    Les textes de requêtes viennent du fichier local queries.jsonl (déjà
    téléchargé par run_bm25_eval.py). Les passages pos/neg viennent du
    dataset HuggingFace streamed (pas de téléchargement complet).

    pos_per_query   : positifs gardés par requête
    neg_per_query   : négatifs gardés par requête (hard negatives)
    max_samples     : nombre total d'exemples (arrête le streaming)
    max_passage_len : limite en caractères du passage
    queries_path    : chemin vers queries.jsonl (MS MARCO local)
    seed            : graine de reproductibilité
    """

    def __init__(
        self,
        split: str = "train",
        pos_per_query: int = 1,
        neg_per_query: int = 7,
        max_samples: Optional[int] = None,
        max_passage_len: int = 800,
        queries_path: str = "data/msmarco/queries.jsonl",
        seed: int = 42,
    ) -> None:
        self.max_passage_len = max_passage_len
        rng = random.Random(seed)
        token = _get_hf_token()

        # Requêtes chargées depuis le fichier local — pas de dépendance réseau
        queries = _load_queries(queries_path)

        stream = self._stream_hf(split, token)
        examples: List[Dict] = []

        for row in stream:
            qid  = str(row.get("qid", ""))
            query_text = queries.get(qid, "")
            if not query_text:
                continue

            # Passages positifs et négatifs — colonnes ['pos', 'neg'] dans ce dataset
            pos_passages = row.get("pos") or row.get("positive_passages") or []
            neg_passages = row.get("neg") or row.get("negative_passages") or []

            if not pos_passages:
                continue

            def _text(p) -> str:
                return p["text"] if isinstance(p, dict) else str(p)

            for p in rng.sample(pos_passages, min(pos_per_query, len(pos_passages))):
                examples.append({"query": query_text, "passage": _text(p), "label": 1})

            for n in rng.sample(neg_passages, min(neg_per_query, len(neg_passages))):
                examples.append({"query": query_text, "passage": _text(n), "label": 0})

            if max_samples and len(examples) >= max_samples:
                break

        rng.shuffle(examples)
        if max_samples:
            examples = examples[:max_samples]

        self.examples = examples
        n_pos = sum(1 for e in examples if e["label"] == 1)
        n_neg = len(examples) - n_pos
        print(f"Dataset '{split}' : {len(examples)} exemples ({n_pos} pos, {n_neg} neg)")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict:
        ex      = self.examples[idx]
        passage = ex["passage"][: self.max_passage_len]
        prompt  = PROMPT_TEMPLATE.format(query=ex["query"], passage=passage)
        label   = "yes" if ex["label"] == 1 else "no"
        return {"prompt": prompt, "label": label, "label_id": ex["label"]}

    @staticmethod
    def _stream_hf(split: str, token: Optional[str]):
        """Stream msmarco-hard-negatives depuis HuggingFace — pas de téléchargement complet."""
        from datasets import load_dataset
        ds = load_dataset(
            "sentence-transformers/msmarco-hard-negatives",
            split="train",
            streaming=True,
            token=token,
        )
        if split != "train":
            ds = ds.skip(500_000)
        return ds
