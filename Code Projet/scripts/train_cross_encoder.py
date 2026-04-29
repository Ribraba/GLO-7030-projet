"""
Script de fine-tuning pour BGE Cross-Encoder Reranker.
Entra238ine le modèle à scorer des paires (requête, passage) pour la pertinence.

Usage:
    python scripts/train_cross_encoder.py \
        --model BAAI/bge-reranker-v2-m3 \
        --dataset msmarco \
        --epochs 3 \
        --batch_size 32 \
        --lr 2e-5 \
        --output_dir results/crossencoder_ft
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import CrossEncoder, InputExample
from sklearn.model_selection import train_test_split
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_factory import get_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Cross-Encoder Reranker")
    parser.add_argument("--model", default="BAAI/bge-reranker-v2-m3", help="Model à fine-tuner")
    parser.add_argument("--dataset", default="msmarco", help="Nom du dataset")
    parser.add_argument("--split", default="train", help="Split d'entraînement")
    parser.add_argument("--data_dir", default="data/", help="Répertoire des données")
    parser.add_argument("--epochs", type=int, default=3, help="Nombre d'époques")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Longueur max")
    parser.add_argument("--val_size", type=float, default=0.1, help="% validation")
    parser.add_argument("--output_dir", default="results/crossencoder_ft", help="Répertoire de sortie")
    parser.add_argument("--seed", type=int, default=42, help="Seed random")
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 60)
    print("Fine-tuning Cross-Encoder Reranker")
    print("=" * 60)
    print(f"Modèle: {args.model}")
    print(f"Dataset: {args.dataset}")
    print(f"Époques: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    
    data_dir = PROJECT_ROOT / args.data_dir
    
    print("\n[1/4] Chargement des données...")
    dataset = get_dataset(args.dataset, data_dir=str(data_dir))
    corpus, queries, qrels = dataset.get_split(args.split)
    
    queries = {qid: q for qid, q in queries.items() if qid in qrels}
    print(f"  corpus: {len(corpus):,}")
    print(f"  queries: {len(queries):,}")
    print(f"  qrels: {len(qrels):,}")
    
    print("\n[2/4] Préparation des données d'entraînement...")
    
    train_examples = []
    
    import random
    random.seed(args.seed)
    
    pos_count = 0
    neg_count = 0
    
    for qid, relevant in tqdm(qrels.items(), desc="Création examples"):
        if qid not in queries:
            continue
        
        query_text = queries[qid].text
        
        positive_pids = [pid for pid, rel in relevant.items() if rel > 0]
        negative_pids = [pid for pid, rel in relevant.items() if rel == 0]
        
        if not positive_pids:
            continue
        
        for pos_pid in positive_pids:
            if pos_pid in corpus:
                pos_text = corpus[pos_pid].text
                example = InputExample(texts=[query_text, pos_text], label=1.0)
                train_examples.append(example)
                pos_count += 1
        
        for neg_pid in negative_pids[:5]:
            if neg_pid in corpus:
                neg_text = corpus[neg_pid].text
                example = InputExample(texts=[query_text, neg_text], label=0.0)
                train_examples.append(example)
                neg_count += 1
    
    train_examples, val_examples = train_test_split(
        train_examples,
        test_size=args.val_size,
        random_state=args.seed
    )
    
    print(f"  Positifs: {pos_count:,}")
    print(f"  Négatifs: {neg_count:,}")
    print(f"  Entraînement: {len(train_examples):,} examples")
    print(f"  Validation: {len(val_examples):,} examples")
    
    print("\n[3/4] Fine-tuning...")
    
    model = CrossEncoder(
        args.model,
        max_length=args.max_seq_length,
        device=device,
    )
    
    train_dataloader = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True)
    
    warmup_steps = int(len(train_dataloader) * 0.1)
    
    model.fit(
        train_dataloader=train_dataloader,
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        warmup_steps=warmup_steps,
        show_progress_bar=True,
    )
    
    print("\n[4/4] Sauvegarde...")
    output_path = PROJECT_ROOT / args.output_dir
    output_path.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    
    print(f"✓ Modèle sauvegardé: {output_path}")
    print("\n=== Fine-tuning terminé ===")


if __name__ == "__main__":
    main()