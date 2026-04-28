"""
Dataset d'entraînement MS MARCO pour le reranker Mistral pointwise.

Chaque exemple est un triplet (requête, passage, label) formaté comme prompt.
Label 1 = pertinent ("yes"), label 0 = non pertinent ("no").

Source : "sentence-transformers/msmarco-hard-negatives" sur HuggingFace.
Chargé en mode streaming — aucun téléchargement complet nécessaire.

Token HuggingFace : copier .env.example → .env et renseigner HF_TOKEN.
"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Optional

from dotenv import load_dotenv
from torch.utils.data import Dataset

load_dotenv()  # charge .env si présent, sans erreur si absent


PROMPT_TEMPLATE = (
    "Query: {query}\n"
    "Passage: {passage}\n"
    "Is this passage relevant to the query? Answer yes or no:"
)


def _get_hf_token() -> Optional[str]:
    """Lit le token HuggingFace depuis .env (via HF_TOKEN)."""
    return os.environ.get("HF_TOKEN") or None


class MSMarcoRerankerDataset(Dataset):
    """
    Dataset pointwise chargé en streaming : un (prompt, label) par exemple.

    pos_per_query   : positifs gardés par requête
    neg_per_query   : négatifs gardés par requête (BM25 + hard negatives)
    max_samples     : nombre total d'exemples à charger (arrête le streaming)
    max_passage_len : limite en caractères du texte de passage
    seed            : graine pour la reproductibilité
    config_path     : chemin vers config.yaml pour lire le token HF
    """

    def __init__(
        self,
        split: str = "train",
        pos_per_query: int = 1,
        neg_per_query: int = 7,
        max_samples: Optional[int] = None,
        max_passage_len: int = 800,
        seed: int = 42,
    ) -> None:
        self.max_passage_len = max_passage_len
        rng = random.Random(seed)
        token = _get_hf_token()

        stream = self._stream_hf(split, token)
        examples: List[Dict] = []

        first_row = True
        for row in stream:
            # Affiche les clés du premier exemple pour déboguer si besoin
            if first_row:
                print(f"Colonnes du dataset : {list(row.keys())}")
                first_row = False

            # Noms de colonnes variables selon la version du dataset HuggingFace
            query = (
                row.get("query")
                or row.get("anchor")
                or row.get("question")
                or ""
            )
            pos_passages = (
                row.get("positive_passages")
                or row.get("positives")
                or row.get("pos")
                or []
            )
            neg_passages = (
                row.get("negative_passages")
                or row.get("negatives")
                or row.get("neg")
                or []
            )

            if not query or not pos_passages:
                continue

            # Normalise le format : accepte {"text": ...} ou une chaîne directe
            def _text(p) -> str:
                return p["text"] if isinstance(p, dict) else str(p)

            for p in rng.sample(pos_passages, min(pos_per_query, len(pos_passages))):
                examples.append({"query": query, "passage": _text(p), "label": 1})

            for n in rng.sample(neg_passages, min(neg_per_query, len(neg_passages))):
                examples.append({"query": query, "passage": _text(n), "label": 0})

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
        """
        Stream le dataset msmarco-hard-negatives depuis HuggingFace.
        Avec streaming=True, aucun fichier n'est téléchargé entièrement.
        """
        from datasets import load_dataset
        ds = load_dataset(
            "sentence-transformers/msmarco-hard-negatives",
            split="train",
            streaming=True,
            token=token,
        )
        if split != "train":
            # Dev proxy : saute les premiers exemples pour avoir des données différentes
            ds = ds.skip(500_000)
        return ds
